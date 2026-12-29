"""Known-reference tests for short paper edges next to dots and strokes."""
from unittest.mock import patch
import numpy as np
from PIL import Image
from adaptive_screen import Lattice
from rim_geometry import Contour
import clean_beta
import inner_tone
import paper_rim
import repair
import surfaces


def sample(period=3.0,angle=.2,kind='rim',seed=104,noise=2.4,polygon=False,h=14.3,width=40.):
    shape=(136,160)
    y,x=np.indices(shape)
    box=clean_beta.Region(80.,68.,width,h,angle,override=.47)
    pts=((-1,-1),(.35,-.8),(1,-1),(.95,.95),(-1,1)) if polygon else ((-1,-1),(1,-1),(1,1),(-1,1))
    q=tuple(tuple(box.point(i,j)) for i,j in pts)
    d,win,_=inner_tone.geometry(q,np.s_[0:shape[0],0:shape[1]])
    grid=Lattice(((1/period,1/period),(1/period,-1/period)),20,25)
    contour=Contour(shape,np.s_[:,:],None,grid,q,d)
    u,v=box.axes()
    along=(x+.5-box.x)*u[0]+(y+.5-box.y)*u[1]
    across=(x+.5-box.x)*v[0]+(y+.5-box.y)*v[1]
    pattern=np.cos(x*2.*np.pi/period+.35)*np.cos(y*2.*np.pi/period-.21)
    dots=(across>1)&(abs(along)<width*.18)
    truth=np.where(dots,170.+60.*pattern,252.-.04*along)
    if kind=='pale':
        truth=247.+8.*pattern
    if kind=='step':
        truth-=14.*(d>0.)
    if kind=='shadow':
        truth-=15.*np.exp(-.5*((d-1.)/1.1)**2)*(across<0.)
    if kind=='line':
        truth-=32.*np.exp(-.5*((d-1.)/.31)**2)
    if kind=='single':
        truth-=15.*np.exp(-.5*((across+h/2.-1.)/.74)**2)
    ink=abs(along-.16*across+5.)<.81
    truth[ink]=29.
    loss=18.*np.exp(-.5*((d-.94)/.76)**2) if kind=='rim' else 0.
    obs=truth-loss*(~dots&~ink)+np.random.default_rng(seed).normal(0.,noise,shape)
    return obs.clip(0.,255.),win,grid,contour,d,truth,box,ink,dots


def solve(*args,**kw):
    a,win,grid,contour,d,truth,box,ink,dots=sample(*args,**kw)
    report={}
    out=paper_rim.refine(a,a,win,box.override,grid,contour,report)
    use=(d>=0.)&(d<2.)&~ink&~dots
    changed=np.rint(out)!=np.rint(a)
    assert not changed[(d>=3.)|ink|(win<=0)].any() and np.all(out>=a)
    assert changed.sum()==report.get('paper_edge_pixels',0)
    if changed.any() and kw.get('polygon'):
        write=np.zeros_like(win)
        write[:,:85]=1.
        masked=paper_rim.refine(a,a,win,box.override,grid,contour,{},write)
        assert np.array_equal(masked,np.where(write,out,a))
    return changed.sum(),np.array([np.abs((z-truth)[use]).mean() for z in (a,out)])

def page(period=3.44,angle=18.,kind='rim',loss=20.):
    a,win,grid,contour,d,truth,box,ink,dots=sample(period,angle,kind)
    # Continue the screen across a wider area beyond the near white edge.
    y,x=np.indices(a.shape)
    surround=((x-box.x)**2+(y-box.y)**2)>31.**2
    a[surround]=164.+65.*(np.cos(x*2*np.pi/period)*np.cos(y*2*np.pi/period))[surround]
    if kind=='rim':
        a-=(loss-18.)*np.exp(-.5*((d-.94)/.76)**2)*(~dots&~ink)
    raw=np.rint(a*(1.-box.override*win)).clip(0,255).astype('uint8')
    return Image.fromarray(raw).convert('RGB'),box,truth,ink,d,dots


# Keep this ablation specific to paper_rim and paper_halo. The final
# dark pass can otherwise fill holes exposed by switching either off.
# test_dark_rim checks the combined pipeline on the same input.
@patch('dark_rim.refine',new=lambda raw,ref,pixels,*args:pixels)
def pipeline(p,ang,case='rim',loss=20.):
    im,box,truth,ink,d,dots=page(p,ang,case,loss)
    def process():
        out,info=repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
        return np.array(out.convert('L'),float),info[0]
    with patch('paper_halo.refine',side_effect=lambda ref,pixels,*a:pixels):
        with patch.object(paper_rim,'refine',side_effect=lambda ref,pixels,*a,**kw:pixels):
            prev,base=process()
        first,report=process()
    after,info=process()
    assert (prev!=first).sum()==report.get('paper_edge_pixels',0)
    extra=first!=after
    assert extra.sum()==info.get('paper_halo_pixels',0)
    if extra.any():
        assert abs(after[extra]-truth[extra]).mean()<abs(first[extra]-truth[extra]).mean()
    diff=prev!=after
    if case!='rim':
        assert not diff.any(),(p,ang,case,diff.sum())
        return
    assert not diff[ink|dots|(d>=3.)].any()
    assert np.all(after>=prev)
    assert info['paper_edge_pixels']==report['paper_edge_pixels']>0
    errs = [abs(a[diff]-truth[diff]).mean() for a in (prev,after)]
    print('Full pipeline',p,ang,int(diff.sum()),np.round(errs,2))
    assert errs[1]<errs[0]*.55


def main():
    for p,angle in ((2.985,.2),(3.44,18.),(4.12,-21.)):
        for poly in (False,True):
            n,errors=solve(p,angle,polygon=poly)
            print('White flank',p,angle,poly,n,np.round(errors,2))
            assert n and errors[1]<.60*errors[0]
            for case in ('pale','shadow','single','clean','step','line'):
                assert not solve(p,angle,case,polygon=poly)[0],(case,p,angle,poly)
        pipeline(p,angle,loss=31.)
    for case in ('single','line','clean','step','pale'):
        pipeline(3.44,18.,case)
    im,box,*_=page()
    with patch.object(paper_rim,'refine',side_effect=AssertionError('unexpected paper calibration')):
        for kind,mode in [('edge',surfaces.GRID),('uniform','flat'),('edge','flat')]:
            repair.restore(im,[box],surface=mode,block_type=kind)
    print('Paper edges, neighboring ink and grid, clipping and mode isolation OK')


if __name__=='__main__':
    main()
