"""Corner recovery on synthetic paper, crossing ink and screened controls."""
from unittest.mock import patch
import numpy as np
import cv2
from PIL import Image
import adaptive_screen
import clean_beta
import engine55
import near_corner
import pixel_trace
import surfaces
from test_page_screen import solve


def sample(angle=3.,period=2.985,kind='both',seed=719):
    y,x=np.indices((148,180))
    box=clean_beta.Region(90.,74.,50.,22.,angle,override=.47)
    sides,_,active=engine55.geometry(x.shape,box.rect())
    d,left,right=sides[2],sides[3],sides[1]
    f=2.*np.pi/period
    dots=np.cos(f*x+.13)*np.cos(f*y-.37)
    truth=168.+59.*dots
    paper=(d<8.8)&(d> -7.)&(left> -7.)&(right> -7.)
    truth[paper]=255.
    ink=((left< -2.25)&(left> -4.6)&(d>-.4))|((right< -1.95)&(right> -5.8)&(d>1.))
    truth[ink]=45.
    if kind=='dots':
        truth[paper&~ink]=248.+7.*dots[paper&~ink]
    if kind=='ramp':
        truth[paper&~ink]-=np.clip(d[paper&~ink]*1.8,0.,18.)
    if kind=='step':
        truth[paper&~ink&(d>0.)]-=10.
    if kind=='stroke':
        truth[paper&~ink&(abs(d-.5)<.48)]=209.
    if kind=='pencil':
        truth[paper&~ink&(abs(left-1.5)<.45)]=236.
    rng=np.random.default_rng(seed)
    a=truth+rng.normal(size=d.shape)*.8
    if kind in ('both','wrap','obstacle'):
        use=paper&~ink&(left>0.)&(left<7.5)&(d>.0)&(d<7.5)&(np.minimum(left,d)<2.5)
        a[use]-=12.+rng.normal(size=use.sum())*3.8
    if kind in ('both','end','obstacle'):
        use=paper&~ink&(right>.3)&(right<15.)&(d>-.46)&(d<1.49)
        a[use]-=np.where(d[use]<.48,44.,33.)+rng.normal(size=use.sum())*2.
    if kind=='obstacle':
        wall=paper&(abs(right-3.5)<.86)
        a[wall]=truth[wall]=24.
        ink|=wall
    grid=adaptive_screen.Lattice(((1/period,1/period),(1/period,-1/period)),22,25)
    a=np.clip(a,0.,255.)
    raw=np.rint(a*(1.-.47*active))
    im=Image.fromarray(raw.clip(0,255).astype('uint8')).convert('RGB')
    return im,box,truth,a,active,grid,d,left,right,ink


def pipeline():
    return sample()[:2]


def run_case(kind='both',angle=3.,period=2.985,link=True,exclusion=False):
    im,box,truth,a,active,grid,d,left,right,ink=sample(angle,period,kind)
    now=a.copy()
    linked=(right>=6.)&(right<13.)&(d>-.46)&(d<1.49)&(a<235.)&~ink
    if link:
        now[linked]=251.
    report={'paper_halo_pixels':int((now!=a).sum())}
    write=active>0.
    limit=None
    if exclusion:
        write &= (left>3.)
        limit=(right>3.).astype(float)
    before=now.copy()
    out=near_corner.refine(a,now,active,box.rect(),np.s_[:,:],grid,limit,report,write)
    changed=out!=before
    assert np.array_equal(now,before)
    assert not np.any(changed&((now!=a)|ink|~write))
    if exclusion:
        assert not np.any(changed&(limit==0.))
    assert report.get('near_corner_pixels',0)==changed.sum()
    assert np.all(out[changed]>now[changed]) and np.max(out)<=255.
    if kind in ('both','end','obstacle','wrap'):
        assert np.all(np.abs(out[changed]-truth[changed])<np.abs(now[changed]-truth[changed]))
    return int((changed&(left<9.)).sum()),int((changed&(right<9.)).sum())


def check_samples():
    for angle in (0.,3.,12.,23.,44.,57.,76.,88.):
        for kind in ('clean','step','dots','stroke','ramp','pencil'):
            assert run_case(kind,angle)==(0,0), (angle,kind)
        left,right=run_case('both',angle)
        assert left>0 and (angle==0. or right>0)
        assert run_case('wrap',angle)==(left,0)
        assert run_case('end',angle)==(0,right)
        assert run_case('end',angle,link=False)==(0,0)
        assert run_case('obstacle',angle)==(left,0)
    for period in (2.985,3.44,4.):
        left,right=run_case('both',12.,period)
        assert min(left,right)>0
        clipped=run_case('both',12.,period,exclusion=True)
        assert 0<clipped[0]<left and 0<clipped[1]<right


def check_pipeline():
    import ui_locale
    import halftone_steps
    im,box=pipeline()
    opts=dict(block_type='uniform',surface=surfaces.GRID)
    trace=pixel_trace.inspect(im,[box],0,**opts)
    out,(report,)=solve(im,[box])
    count=report['near_corner_pixels']
    assert count==trace.count('corner')==report['corner_paper_pixels']>0
    assert trace.facts['corner_near_counts']==[0,0,0,count]
    with patch.object(near_corner,'refine',side_effect=lambda old,now,*args:now):
        baseline,(old,)=solve(im,[box])
    assert not old.get('corner_paper_pixels')
    diff=np.asarray(out,dtype=int)-np.asarray(baseline,dtype=int)
    assert np.min(diff)>=0 and 0<np.count_nonzero(diff)<=count
    lang=ui_locale.LANG
    try:
        for setting,term in [('en','Local check'),('zh','近距复核'),('ja','近距離再検証')]:
            ui_locale.LANG=setting
            assert term in halftone_steps.details(trace,'corner')[-1]
    finally:
        ui_locale.LANG=lang


if __name__=='__main__':
    cv2.setNumThreads(1)
    check_samples()
    check_pipeline()
    print('Near corners, halo continuity, line protection, clipping and inspector OK')
