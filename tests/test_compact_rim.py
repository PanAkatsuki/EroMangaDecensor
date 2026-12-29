"""Synthetic compact edges with independent background, ink and stroke controls."""
import cv2
import numpy as np
from PIL import Image
from unittest.mock import patch
from test_balance_rim import sample
from test_page_screen import solve
import balance_rim
import compact_rim
import pixel_trace
import surfaces
from adaptive_screen import Lattice
from rim_geometry import Contour

def tiny(p=2.984,angle=53.,sign=1,kind='halo',width=14.,height=7.6,amp=48.,noise=2.,clip=None):
    return sample(p,angle,sign,amp=amp,width=width,height=height,noise=noise,kind=kind,clip=clip)


def apply(p,b,values,mask,prev=None,write=None):
    grid=Lattice(((1./p,1./p),(1./p,-1./p)),0,0)
    c=Contour(values.shape,np.s_[:,:],b.rect(),grid)
    report={}
    out=balance_rim.refine(values if prev is None else prev,values,mask,c,grid,report,
                           (mask>0.) if write is None else write)
    return out,report


def pipeline():
    return tiny()[:2]


def controls():
    for p in (2.984,3.44,4.):
        for angle in (0.,12.,23.,44.,53.,78.):
            for kind in ('line','shadow','step','clean','blank','cross'):
                _,b,d,truth,data,mask=tiny(p,angle,kind=kind)
                old=data.copy()
                out,r=apply(p,b,data,mask)
                assert np.array_equal(old,data)
                if kind!='cross':
                    assert not r and np.array_equal(data,out),(p,angle,kind)
                else:
                    assert np.array_equal(out[truth<60.],data[truth<60.])
                    assert np.sum(abs(out-truth))<=np.sum(abs(data-truth))
    # Protected, previously edited, and cropped pixels remain identical.
    _,b,d,truth,data,mask=tiny()
    y,x=np.indices(data.shape)
    full,r=apply(2.984,b,data,mask)
    assert r.get('compact_rim_pixels',0)>0
    clipped,_=apply(2.984,b,data,mask,write=x<84)
    assert np.array_equal(clipped,np.where(x<84,full,data))
    prior=data.copy()
    prior[y<71]-=1.
    kept,_=apply(2.984,b,data,mask,prev=prior)
    assert np.array_equal(kept,np.where(y<71,data,full))
    assert np.array_equal(apply(2.984,b,data,mask*0.)[0],data)
    # With no real core, no amount of surrounding texture authorizes a write.
    _,b,d,_,data,mask=tiny(height=4.)
    assert np.array_equal(apply(2.984,b,data,mask)[0],data)


def independent():
    # A defect on just one long edge must not move any other edge.
    import engine55
    _,b,d,truth,data,mask=tiny()
    axes,_,_=engine55.geometry(data.shape,b.rect())
    first=np.argmin(axes,axis=0)==0
    only=np.where(first,data,truth)
    out,r=apply(2.984,b,only,mask)
    assert r['compact_rim_pixels']>0
    assert not np.any((only!=out)&~first)
    # An isolated spot cannot drive a coherent correction.
    spot=truth.copy()
    ix=np.argmin(abs(d)+.01*abs(axes[3]-6.))
    spot.flat[ix]+=40.
    assert np.array_equal(apply(2.984,b,spot,mask)[0],spot)


def diagnostics():
    import halftone_steps as steps
    import ui_locale
    import repair
    opts=dict(surface=surfaces.GRID,block_type='uniform')
    for clip in (None,8.):
        im,b,*_=tiny(clip=clip)
        t=pixel_trace.inspect(im,[b],0,**opts)
        r=t.report
        assert t.facts['compact_edges']>0
        assert r['compact_rim_pixels']==r['balance_pixels']==t.count('balance_rim')
        if clip:
            assert t.facts['rim_recheck']
        before,after=t.pair('balance_rim')
        assert not np.any(before[~t.owned]!=after[~t.owned])
        for lang in ('en','zh','ja'):
            with patch.object(ui_locale,'LANG',lang):
                label=steps.word('compact_rim',t.facts['compact_edges'],
                                 t.facts['compact_requested'],r['compact_rim_pixels'])
                assert label in steps.details(t,'balance_rim')[-1]
    im,b,*_=tiny(height=5.)
    t=pixel_trace.inspect(im,[b],0,**opts)
    assert t.facts['compact_requested'] and t.facts['balance_writable']
    assert steps.word('compact_missing') in steps.details(t,'balance_rim')[-1]
    with patch.object(compact_rim,'proposals',side_effect=AssertionError('unexpected compact stage')):
        for kind,mode in [('uniform','flat'),('edge','flat'),('edge',surfaces.GRID)]:
            repair.restore(im,[b],block_type=kind,surface=mode)


def integration():
    scores=[]
    for p in (2.984,3.44,4.):
        for angle in (0.,23.,45.,53.,76.):
            for sign in (1,-1):
                im,b,d,truth,*_=tiny(p,angle,sign)
                with patch.object(compact_rim,'proposals',return_value=({},0,0,0)):
                    old,_=solve(im,[b])
                out,(r,)=solve(im,[b])
                changed=old!=out
                sel=(d> -1.)&(d<2.35)
                scores.append([abs(img-truth)[sel].mean() for img in (old,out)])
                assert r.get('compact_rim_pixels',0)==int(changed.sum())>0,(p,angle,sign,scores[-1])
                assert scores[-1][1]<scores[-1][0]
                assert not changed[(d< -1.15)|(d>=2.55)].any()
    print(len(scores),'compact boxes, edge MAE before / after',np.round(np.mean(scores,axis=0),3))


if __name__=='__main__':
    cv2.setNumThreads(1)
    independent()
    diagnostics()
    controls()
    integration()
    print('Shared samples, per-side decisions, stroke protection and diagnostics OK')
