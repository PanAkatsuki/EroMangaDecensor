"""Separate single-ink, direct RGB and differential-response decoders."""
import cv2
import numpy as np

import color_chroma
import color_response
import color_small
import color_transmission
from color_measure import blur
import pixel_trace as audit


def tone_restore(y,depth,mask,alpha,floor,period):
    # 有色油墨本身具有亮度，仅对墨色上方的信号反算。避免将暗墨和压缩下冲变成黑斑。
    tr=1.-alpha*mask
    corrected=y+np.maximum(y-floor,0.)*(1./tr-1.)
    corrected=np.minimum(corrected,255.).astype('f')
    if not period:
        # 平滑区域的小幅去量化。高反差边缘、线稿和周期网纹不参与。
        avg=cv2.blur(corrected,(3,3))
        sd=np.sqrt(np.maximum(0.,cv2.blur(corrected*corrected,(3,3))-avg*avg))
        smooth=cv2.bilateralFilter(corrected,5,9.,1.15)
        mix=np.clip((16.-sd)/11.,0.,1.)*mask
        corrected+=.64*mix*(smooth-corrected)
    return corrected


def _single_ink(raw,y,pal,depth,mask,alpha,floor,small,screened):
    restored=tone_restore(y,depth,mask,alpha,floor,screened)
    if audit.active():audit.color_step('rgb_tone',raw+(restored-y)[...,None])
    if small is not None:
        restored=color_small.stabilize(restored,mask,small,floor,alpha)
        if audit.active():audit.color_step('rgb_small',raw+(restored-y)[...,None])
    # 局部色度按反算后的低频明度求值。保留部分原有色差细节以衔接网纹，
    # 跨边色度已参与编码，外框内的柔边也按低频覆盖率渐变。
    low=blur(y)
    new=blur(restored)
    detail=raw-y[...,None]-pal.chroma(low)
    spread=np.maximum(mask,blur(mask))
    amount=np.clip((spread-.005)*1.45,0.,1.)[...,None]
    residual=np.clip(detail,-9.,9.)
    if small is not None:
        amount=np.clip((spread-.005)*4.,0.,1.)[...,None]
        residual*=.4
    chroma=pal.chroma(new)+.55*residual
    fixed=restored[...,None]+(raw-y[...,None])*(1.-amount)+amount*chroma
    audit.color_step('rgb_chroma',fixed)
    return fixed,spread


def _direct(raw,y,ink,mask,alpha,floor,toned):
    tr=np.maximum(.05,1.-mask*alpha)
    fixed=ink+(raw-ink)/tr[...,None]
    if toned:
        fixed=np.where((y>=floor)[...,None],fixed,raw)
    return fixed


def decode(raw,y,pal,depth,contour,reading,mask,manual,floor,alpha,report):
    """Choose a decoder on original samples. No decoder consumes another's RGB output."""
    if (reading.small is None and reading.count and (not pal.toned or reading.needs_response)
            and not report.get('color_gradient_fit')):
        output=color_response.restore(raw,depth,contour,mask,report,reading.measured,manual)
        if output is not None:
            report.update(color_toned=False,color_model='response')
            return output
    if reading.needs_response:
        return
    if pal.toned and not pal.full_chroma:
        report['color_model']='ink_curve'
        return _single_ink(raw,y,pal,depth,mask,alpha,floor,reading.small,bool(report['period_px']))

    report['color_model']='direct'
    fixed=_direct(raw,y,reading.ink,mask,alpha,floor,pal.toned)
    audit.color_step('rgb_direct',fixed)
    if reading.gradient:
        adjusted=color_transmission.align(mask,contour,reading.gradient,report)
        if adjusted is not mask:
            fixed=_direct(raw,y,reading.ink,adjusted,alpha,floor,pal.toned)
            mask=adjusted
        audit.color_step('rgb_align',fixed)
    if pal.toned and pal.full_chroma and reading.small is None:
        fixed,mask=color_chroma.align(raw,y,fixed,depth,mask,pal,report)
        audit.color_step('rgb_ink_edge',fixed)
    return fixed,mask
