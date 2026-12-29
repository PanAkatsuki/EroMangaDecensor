"""Weak white rims, gradients, actual strokes, masks and existing corrections."""
from unittest.mock import patch
import cv2
import numpy as np

import paper_halo
from test_paper_span import sample

def fixture(kind,angle,period,seed,polygon=False):
    a,box,grid,contour,active,truth,paper,pencil,z=sample(
        angle=angle,period=period,kind='clean',width=25.,seed=seed,polygon=polygon)
    noise=np.random.default_rng(seed).normal(size=a.shape)
    if kind in ('weak','cross'):
        # A gray dip straddles the boundary. Paper farther inside is also
        # slightly darker, so the target has to respect both local levels.
        a[paper]-=(8.*np.exp(-.5*((z[paper]-.16)/.72)**2)+1.6*active[paper])
        if kind=='cross':
            a[pencil]=169.
    elif kind in ('gradient','gray'):
        shade=251.+noise*3.
        fade=np.clip((z+1.5)/2.,0.,1.) if kind=='gradient' else (z>-.5).astype(float)
        a[paper]=np.clip(a*(1.-fade)+shade*fade,0.,255.)[paper]
    elif kind=='dots':
        y,x=np.indices(a.shape)
        f=2.*np.pi/period
        a[paper]=(251.+4.*np.cos(x*f)*np.cos(y*f))[paper]
    elif kind=='stroke':
        a[paper]-=12.*np.exp(-.5*((z[paper]-.08)/.30)**2)
    elif kind=='solid':
        a[paper]-=9.*(abs(z[paper])<.7)
    elif kind=='step':
        a[paper&(z>0.)]=250.
    elif kind=='shadow':
        a[paper]-=9.*np.exp(-.5*((z[paper]-1.7)/1.4)**2)
    elif kind=='inside':
        a[paper&(z>.2)&(z<1.3)]-=10.
    return a,grid,contour,active,truth,paper,pencil,z


def check(kind,angle,period,seed,polygon=False):
    a,g,c,active,truth,paper,pen,z=fixture(kind,angle,period,seed,polygon)
    info={}
    out=paper_halo.refine(a,a,active,g,c,info)
    mask=np.rint(out)!=np.rint(a)
    n=info.get('mild_halo_pixels',0)
    assert not mask[~paper|(active<=0.)|~c.valid].any()
    if kind=='cross':
        assert np.array_equal(a[pen],out[pen])
    elif kind!='weak':
        assert n==0,(kind,angle,seed,n)
    else:
        assert n==int(mask.sum()) and n>0,(angle,period,seed,polygon,info)
        assert np.all(out>=a) and np.max(out-a)<=10.
        assert np.abs(out[mask]-truth[mask]).mean()<np.abs(a[mask]-truth[mask]).mean()
        again=paper_halo.refine(a,out,active,g,c,{})
        assert np.array_equal(again[mask],out[mask])
        write=np.zeros_like(active)
        write[:,:97]=1.
        clipped={}
        partial=paper_halo.refine(a,a,active,g,c,clipped,write)
        assert np.array_equal(partial,np.where(write,out,a))
        assert clipped.get('mild_halo_pixels',0)==int(np.count_nonzero(mask&(write>0)))
    return n


def pipeline():
    # Simulate a slight local registration error in a translucent overlay.
    import engine55, halftone_steps, pixel_trace, repair, surfaces, ui_locale
    from PIL import Image
    a,g,c,active,truth,paper,pen,z=fixture('clean',55,2.98,121)
    box=sample(angle=55,period=2.98,kind='clean',width=25.,seed=121)[1]
    a[paper]-=3.*np.exp(-.5*((z[paper]-.16)/.72)**2)+1.6*active[paper]
    mask=active.copy()
    mask[paper]=engine55.cdf((z[paper]-.13)/.535)
    raw=np.rint(a*(1.-mask*box.override)).clip(0.,255.).astype('uint8')
    im=Image.fromarray(raw).convert('RGB')
    opts=dict(surface=surfaces.GRID,block_type='uniform')
    with patch.object(paper_halo,'_mild_runs',return_value=None):
        old,_=repair.restore(im,[box],**opts)
    result,(info,)=repair.restore(im,[box],**opts)
    trace=pixel_trace.inspect(im,[box],0,**opts)
    before,after=[np.asarray(img.convert('L'),float) for img in (old,result)]
    diff=after!=before
    n=info['mild_halo_pixels']
    assert n==trace.facts['mild_halo_pixels']==diff.sum()>0
    assert not diff[~paper|(active<=0.)].any()
    assert abs(after[diff]-truth[diff]).mean()<abs(before[diff]-truth[diff]).mean()
    assert np.array_equal(np.asarray(result)[trace.region],trace.image)
    for lang in ('zh','en','ja'):
        with patch.object(ui_locale,'LANG',lang):
            for name in ('paper','halo'):
                details=halftone_steps.details(trace,name)[-1]
                assert halftone_steps.word('mild_count',n) in details
    return im,box


def main():
    cv2.setNumThreads(1)
    pipeline()
    for kind in ('weak','cross','gradient','gray','dots','stroke','solid','step','shadow','inside','clean'):
        sizes=[check(kind,angle,2.98,seed)
               for angle in (0,12,26,44,67,85) for seed in (121,122,123,124)]
        print(kind,sum(n>0 for n in sizes),sum(sizes))
    for angle,period in ((0,2.98),(55,3.46),(-67,4.0)):
        for polygon in (False,True):
            check('weak',angle,period,121,polygon)
    # A pale narrow line with flat sides is not a faded paper boundary.
    for width in (.55,.7,.8,1.,1.25):
        for angle in (0,2,12,26,38,44,60,67,75,85,90):
            a,g,c,active,_,paper,_,z=fixture('clean',angle,2.98,121)
            a[paper&(abs(z)<width)]-=8.
            info={}
            paper_halo.refine(a,a,active,g,c,info)
            assert not info.get('mild_halo_pixels'),(angle,width)
    # Report only the changed pixels within the final write mask.
    a,g,c,active,*_=fixture('weak',26,2.98,123)
    with patch.object(paper_halo.audit,'active') as active_trace:
        out=paper_halo.refine(a,a,active,g,c,{})
        mark=active_trace.return_value.mark_mild_halo
        mark.assert_called_once()
        assert np.array_equal(mark.call_args.args[0],np.rint(a)!=np.rint(out))
    print('Faint halo checks passed.')


if __name__=='__main__':
    main()
