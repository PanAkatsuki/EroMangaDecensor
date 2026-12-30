"""Detect locally blurred ink chroma on otherwise flat single-ink pages."""
import cv2
import numpy as np

from color_measure import luma


def _choose(y,raw,depth,palette):
    # On almost-flat pages the global chroma assessment may only see flat
    # fields. Validate the edge in alternating spatial blocks around the box.
    yy,xx=np.nonzero((abs(depth)<1.9)&(y>palette.floor-3.))
    if len(yy)<56:
        return
    light=y[yy,xx]
    delta=raw[yy,xx]-light[:,None]
    axis=(palette.ink-palette.floor)/max(20.,255.-palette.floor)
    def error(values):
        return np.mean(abs(delta-(255.-values[:,None])*axis),axis=1)
    initial=error(light)
    changed=initial>1.5
    if changed.sum()<.45*len(yy):
        return
    train=((xx//4+yy//4)%2==0)&changed
    test=changed&~train
    if min(train.sum(),test.sum())<14:
        return
    # Quantization and slight hue variation are expected. A genuine color
    # transition that does not follow blurred luminance fails this test.
    best=None
    for sigma in (.5,.7,1.,1.35,1.75):
        low=cv2.GaussianBlur(y,(0,0),sigma)
        loss=error(low[yy,xx])
        score=np.mean(np.minimum(loss[train],9.))
        if best is None or score<best[0]:
            best=score,sigma,loss,low
    _,sigma,loss,low=best
    for part in (train,test):
        if (np.median(loss[part])>1.8 or
                np.mean(loss[part]<.60*initial[part])<.72):
            return
    return sigma,axis,low


def align(raw,y,fixed,depth,mask,palette,report):
    """Preserve source hue residuals and the full-resolution luma channel."""
    fit=_choose(y,raw,depth,palette)
    if fit is None:
        return fixed,mask
    sigma,axis,before=fit
    light=luma(fixed.clip(0.,255.)).astype('f')
    after=cv2.GaussianBlur(light,(0,0),sigma)
    original=raw-y[...,None]
    residual=original-(255.-before[...,None])*axis
    # Apply only the band the measured chroma blur can have reached. A
    # conflicting local color, crossing detail or highlight retains its hue.
    width=3.*sigma+1.
    weight=np.clip((width-abs(depth))/max(1.,sigma),0.,1.)
    weight*=np.clip((7.-np.max(abs(residual),axis=2))/4.,0.,1.)
    expected=light[...,None]+original+(before-after)[...,None]*axis
    result=fixed+weight[...,None]*(expected-fixed)
    support=np.maximum(mask,cv2.GaussianBlur(mask,(0,0),sigma)*weight)
    report['color_chroma_sigma']=sigma
    return result,support
