"""Paired edge evidence on a mixed background. No private pages required."""
from unittest.mock import patch

import flat_continuity
import flat_guided

import numpy as np
from PIL import Image

from clean_beta import Region
import engine55, flat_local, flat_restore, halftone_steps, pixel_trace, repair
from rim_geometry import Contour


def sample(angle,case,center_y=76.8):
    shape=(156,178)
    box=Region(88.,center_y,122.,28.,angle,override=.56)
    faces,_,coverage=engine55.geometry(shape,box.rect())
    d=np.minimum.reduce(faces)
    u=faces[3]-box.w/2
    v=faces[0]-box.h/2
    truth=190.+.045*u
    # Staggered highlights and shadows cross the wider sampling strips.
    curve=d+.68*np.cos(u*.46)
    truth[(curve>2.5)&(curve<4.05)]=236.
    truth[(curve< -3.1)&(curve> -4.25)]=121.
    ink=(abs(u+.24*v-6.*np.sin(.17*v))<1.3)|(abs(u-.31*v+38.)<1.35)
    truth[ink]=24.
    if case=='line':
        truth[(d>.16)&(d<1.48)&~ink]-=29.
    if case=='step':
        truth[(d>0.)&~ink]-=22.
    if case=='glint':
        truth[(d<-.2)&(d> -1.35)&~ink]+=21.
    band=(u< -4.)&(abs(u)<54.)&(case=='ring')
    ripple=(.046*np.exp(-.5*((d+.78)/.41)**2)
            -.068*np.exp(-.5*((d-.76)/.56)**2))
    raw=np.rint(truth*(1.-box.override*coverage+band*ripple)).clip(0.,255.)
    return box,raw,truth,d,coverage,ink,band


# Both later passes can also repair the disabled baseline.
@patch.object(flat_guided, "refine", lambda patch, current, *args, crossing=None: current)
@patch.object(flat_continuity, "refine", lambda patch, current, *args: current)
def check_pair(angle,center_y):
    box,raw,truth,d,cov,ink,band=sample(angle,'ring',center_y)
    im=Image.fromarray(raw.astype('uint8'))
    with patch.object(flat_local,'refine',lambda raw,base,final,*args:final):
        ref=repair.restore(im,[box],algorithm='flat')[0]
    result,(report,)=repair.restore(im,[box],algorithm='flat')
    before=np.asarray(ref.convert('L'),float)
    after=np.asarray(result.convert('L'),float)
    changed=before!=after
    assert not changed[ink|~band|(cov==0.)].any()
    assert changed.sum()==report['flat_local_pixels']>10
    assert 0<report['flat_local_windows']<=report['flat_local_checked']
    errors=[abs(a[changed]-truth[changed]).mean() for a in (before,after)]
    assert errors[1]<.75*errors[0]
    assert (after>before).any() and (after<before).any()
    print('Local rim',angle,'MAE on changed pixels',np.round(errors,2))
    trace=pixel_trace.inspect(im,[box],0,algorithm='flat')
    assert trace.count('flat_local')==changed.sum()
    assert all(halftone_steps.details(trace,'flat_local'))
    assert np.array_equal(trace.image[:,:,0],after[trace.region])


def controls():
    # Noise on a real highlight or a parallel pen line can look like the
    # missing half of a ripple. Test the full pipeline with both polarities.
    checked=0
    for angle in (0.,12.,45.,90.):
        for case in ('line','clean','step','glint'):
            box,raw,truth,d,cov,ink,band=sample(angle,case)
            contour=Contour(raw.shape,np.s_[:,:],box.rect(),None)
            for sigma in (0.,4.):
                signal=raw+np.random.default_rng(round(angle)).normal(0,sigma,raw.shape)
                base=signal/(1.-box.override*cov)
                report={}
                flat_restore.refine(signal,base,cov,d,box.override,report,cov>0,contour=contour)
                checked+=report.get('flat_local_checked',0)
                assert not report.get('flat_local_pixels'),(angle,case,sigma)
    assert checked>0


def guards():
    box,raw,truth,d,cov,ink,band=sample(12.,'ring')
    contour=Contour(raw.shape,np.s_[:,:],box.rect(),None)
    base=raw/(1.-box.override*cov)
    # Replay the identical failed windows, withholding the actual changed
    # pixels as protected strokes, previous writes and immutable borders.
    with patch.object(flat_local,'refine',wraps=flat_local.refine) as retry:
        flat_restore.refine(raw,base,cov,d,box.override,{},cov>0,contour=contour)
    raw,base,prior,alpha,contour,allowed,protected,_,failed=retry.call_args.args
    def run():
        return flat_local.refine(raw,base,prior,alpha,contour,allowed,protected,{},failed)
    changed=run()!=prior
    assert changed.any()
    allowed[changed]=False
    assert not (run()!=prior)[changed].any()
    allowed[changed]=True
    protected[changed]=True
    assert not (run()!=prior)[changed].any()
    protected[changed]=False
    contour.border_fixed=changed
    assert not (run()!=prior)[changed].any()
    contour.border_fixed=None
    prior=prior.copy()
    prior[changed]+=2.
    assert not (run()!=prior)[changed].any()


if __name__=='__main__':
    check_pair(0.,76.3)
    check_pair(12.,76.8)
    check_pair(45.,76.8)
    controls()
    guards()
    print('Local rim controls, guards and inspector passed')
