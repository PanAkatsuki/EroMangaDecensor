"""Check narrow rims against known gradients, line art and clean controls."""
import cv2
import numpy as np
from PIL import Image

import clean_beta, engine55, frame_edit, inner_tone, pixel_trace, repair


def fixture(angle,polygon=False,case='seam'):
    y,x=np.indices((182,222))
    r=clean_beta.Region(110.2,90.6,142.,36.,angle,override=.56)
    sides,_,cover=engine55.geometry(x.shape,r.rect())
    d=np.minimum.reduce(sides)
    if polygon:
        pts=tuple(r.point(u,v) for u,v in
                  ((-1,-.6),(-.73,-1),(1,-.8),(.94,1),(-.19,.62),(-1,.98)))
        r=frame_edit.inner_shape(r,pts)
        d,cover,_=inner_tone.geometry(pts,np.s_[0:182,0:222])
    truth=193.+.16*x-.06*y
    ink=abs(x-86.-.17*y)<1.25
    if case=='stroke':
        ink|=(abs(d-.9)<.45)&(x<108)
    truth[ink]=19.
    transmission=1.-r.override*cover
    if case=='seam':
        # Ringing on a partially transparent bar with a dark inner lobe
        # and a weaker bright outer lobe. No waveform is added to truth.
        transmission-=.060*np.exp(-.5*((d-.93)/.44)**2)
        transmission+=.044*np.exp(-.5*((d+.81)/.39)**2)
    raw=np.rint(truth*transmission).clip(0,255).astype('uint8')
    return Image.fromarray(raw),r,truth,d,ink


def test_ringing():
    # The pre-correction pipeline leaves ~15-17 inner and ~4 outer gray
    # levels of mean absolute error here. Check the two lobes separately.
    for angle,polygon in ((11.,False),(44.,False),(17.,True)):
        im,r,truth,d,ink=fixture(angle,polygon)
        out,(report,)=repair.restore(im,[r],algorithm='flat')
        actual=np.asarray(out.convert('L'),float)
        error=abs(actual-truth)
        dark=error[~ink & (d>.55) & (d<1.4)].mean()
        light=error[~ink & (d> -1.22) & (d<-.48)].mean()
        print('Flat seam',angle,polygon,'inner/outer MAE',np.round([dark,light],2))
        assert dark<9. and light<3.2, (angle,dark,light)
        assert error[ink & (abs(d)<1.7)].mean()<2.
        assert error[d>4.].mean()<1.
        assert np.array_equal(actual[d< -2.],np.asarray(im)[d< -2.])

        trace=pixel_trace.inspect(im,[r],0,algorithm='flat')
        assert trace.count('flat_seam')==report['flat_seam_pixels']>0
        assert np.array_equal(trace.image[:,:,0],actual[trace.region])
        ids=trace.layers['flat_seam'].indices
        assert not ink[trace.region].ravel()[ids].any()


def test_controls():
    for case in ('clean','stroke'):
        im,r,truth,d,ink=fixture(11.,case=case)
        out,(report,)=repair.restore(im,[r],algorithm='flat')
        error=abs(np.asarray(out.convert('L'),float)-truth)
        assert report.get('flat_seam_pixels',0)==0
        assert error[abs(d)<1.5].mean()<1.
        assert error[ink & (abs(d)<1.5)].max()<4.


if __name__=='__main__':
    cv2.setNumThreads(1)
    test_controls()
    test_ringing()
