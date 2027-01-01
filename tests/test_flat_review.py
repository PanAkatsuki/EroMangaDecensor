"""Regression tests for subpixel residuals, clean ink and actual tonal steps."""
from unittest.mock import patch
import numpy as np
from PIL import Image

import clean_beta as app
import engine55, pixel_trace, repair


def sample(angle,case):
    y,x=np.indices((154,170))
    box=app.Region(83.2,76.39,114.,28.4,angle,override=.56)
    sides,_,cov=engine55.geometry(x.shape,box.rect())
    d=np.minimum.reduce(sides)
    u=sides[3]-box.w*.5
    truth=186.+.11*x+.065*y
    ink=abs(u-.33*(sides[0]-box.h*.5)+24.)<1.1
    truth[ink]=22.
    if case=='step':
        truth[d>0]-=22.
    if case=='stroke':
        truth+=np.random.default_rng(953).normal(0.,3.,x.shape)
        truth[(d>.55)&(d<1.55)]-=33.
    strength,rise,width={
        'stroke':(0.,0.,1.),'clean':(0.,0.,1.),
        'weak':(.022,.014,.37),'thin':(.048,.027,.21),
        'faint':(.045,.009,.38)
    }.get(case,(.054,.042,.43))
    ripple=(rise*np.exp(-.5*((d+.83)/.39)**2)
            -strength*np.exp(-.5*((d-1.12)/width)**2))
    where=(u<0.) if case=='half' else np.ones_like(ink)
    observed=truth*(1.-box.override*cov+ripple*where)
    im=Image.fromarray(np.rint(observed).clip(0,255).astype('uint8'))
    result,(meta,)=repair.restore(im,[box],algorithm='flat')
    actual=np.asarray(result.convert('L'),float)
    err=abs(actual-truth)
    assert np.array_equal(actual[d< -2.],np.asarray(im)[d< -2.])
    if case in ('clean','stroke'):
        assert meta['flat_review_pixels']==0,(angle,case,meta['flat_review_pixels'])
    if case=='half':
        # The inverse estimates the original blur per side, so the quiet
        # half already contains estimation error. Check for *new* writes.
        with patch('flat_review.refine',side_effect=lambda raw,base,final,*args,**kwargs:final):
            ref=repair.restore(im,[box],algorithm='flat')[0]
        quiet=(u>5.)&(abs(d)<1.6)
        assert np.array_equal(actual[quiet],np.asarray(ref.convert('L'))[quiet])
    if case=='weak' and angle==21:
        trace=pixel_trace.inspect(im,[box],0,algorithm='flat')
        assert trace.count('flat_review')==meta['flat_review_pixels']>0
        assert np.array_equal(trace.image[:,:,0],actual[trace.region])
        assert meta['flat_review_sides']
    return err[where&~ink&(abs(d-1.12)<.52)].mean()


if __name__=='__main__':
    for case,limit in (('clean',1.),('stroke',5.),('weak',2.1),('faint',4.4),
                       ('thin',2.3),('half',1.65),('step',3.6)):
        errors=[sample(a,case) for a in (0,21,45,72,90)]
        print(case,np.round(errors,2))
        assert np.mean(errors)<limit,(case,errors)
