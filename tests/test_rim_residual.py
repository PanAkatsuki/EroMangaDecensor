"""Regression coverage for late contour-local grid decisions in v2."""
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
import cv2
from PIL import Image

import adaptive_screen
import clean_beta as api
import engine55
import frame_edit
import halftone_steps
import inner_tone
import pixel_trace
import repair
import rim_local
from test_phase_local import OPTS


def fixture(poly=True,kind='soft',pitch=2.46):
    y,x=np.indices((144,170))
    box=api.Region(85.,72.,68.,23.,19.5,override=.69)
    if poly:
        shape=((-1.,-.93),(-.34,-.9),(-.2,-.4),(.05,-.88),(.94,-1.),
               (1.,.53),(.81,.92),(-.79,1.),(-1.,.72))
        vertices=tuple(tuple(box.point(a,b)) for a,b in shape)
        box=frame_edit.inner_shape(box,vertices)
        d,mask,_=inner_tone.geometry(vertices,np.s_[0:144,0:170])
    else:
        sides,_,mask=engine55.geometry(x.shape,box.rect())
        d=np.minimum.reduce(sides)
    clean=170.+20.*np.cos((x+y)*2.*np.pi/pitch+.15)+27.*np.cos((x-y)*2.*np.pi/pitch-.42)
    if kind=='shadow':
        clean-=26.*np.exp(-.5*((d-.28)/.79)**2)
    if kind=='blank':
        clean.fill(178.)
    if kind=='soft':
        mask=engine55.cdf(d/.84)
    raw=clean*(1.-box.override*mask)
    im=Image.fromarray(np.rint(raw).astype('uint8')).convert('RGB')
    return im,box,d,clean


def check(poly,kind,independent):
    page,box,d,truth=fixture(poly,kind)
    # Suppress only the full-size detector. The edge estimator must verify
    # the pattern again using the original page, even with no other boxes.
    with patch.object(adaptive_screen,'detect',return_value=None) if independent else nullcontext():
        q=pixel_trace.inspect(page,[box],0,**OPTS)
        result,(meta,)=repair.restore(page,[box],**OPTS)
    n=q.count('rim_local')
    assert np.array_equal(np.asarray(result)[q.region],q.image)
    assert n==meta.get('rim_local_pixels',0)
    assert meta['opacity_used']==box.override
    if kind!='soft':
        assert n==0,(poly,kind,n)
        return
    assert q.facts['rim_local_checked']>=2
    if not poly:
        # The regular rectangle inverse fits this exact Gaussian already.
        # A successful local check need not imply another correction.
        band=abs(d[q.region])<1.55
        assert n==0 and np.mean(abs(q.image[:,:,0]-truth[q.region])[band])<3.
        return 0
    assert n>0
    if independent:
        assert not meta['period_px'] and q.facts['rim_local_independent']
        assert abs(meta['rim_local_period']-2.46)<.05
    assert halftone_steps.details(q,'rim_local')[-1]
    pre,post=q.pair('rim_local')
    delta=np.any(pre!=post,axis=2)
    assert not np.any(delta&(abs(d[q.region])>=1.56))
    error=lambda a:np.mean(abs(a[:,:,0][delta]-truth[q.region][delta]))
    assert error(post)<error(pre),(poly,independent,error(pre),error(post))
    print('polygon',poly,'independent',independent,'pixels',n,'MAE',round(error(pre),2),round(error(post),2))
    return meta.get('rim_local_recheck',0)


def controls():
    # Three dark bands in the raw input represent a real shadow, even
    # if an earlier correction has already lifted half of those pixels.
    d=np.repeat(np.arange(-3.,3.,.1),4)
    pred=np.full_like(d,175.)
    signal=pred*(1.-.69*engine55.cdf(d/engine55.SIGMA))
    assert rim_local._observed(d,pred,pred,signal-16.,.69,4.) is None
    assert rim_local._observed(d,pred,pred,signal,.69,4.)==(0.,False)
    assert rim_local._observed(d,pred,pred,signal-16.*np.sign(d),.69,4.)==(-1.,False)


if __name__=='__main__':
    cv2.setNumThreads(1)
    controls()
    for poly in (False,True):
        check(poly,'shadow',False)
        check(poly,'blank',True)
        passes=sum(check(poly,'soft',independent) for independent in (True,False))
        assert (passes>0)==poly
