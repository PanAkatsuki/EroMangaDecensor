"""Reference tests for a gray rim on white paper and between nearby strokes."""
import numpy as np
import test_paper_span as patches,paper_halo,repair,surfaces
from PIL import Image
from unittest.mock import patch

def example(angle,period,polygon=False,kind='rim',width=19.):
    a,box,grid,contour,cov,truth,paper,pencil,z=patches.sample(
        period=period,angle=angle,polygon=polygon,kind='clean',width=width)
    if kind=='rim':
        a[paper]-=30.*np.exp(-.5*(z[paper]/.62)**2)
    if kind=='ink':
        a[paper]-=30.*np.exp(-.5*(z[paper]/.62)**2)
        a[pencil]=66.
    if kind=='step':
        a[paper&(z>0.)]=228.
    if kind=='line':
        a[paper]-=34.*np.exp(-.5*((z[paper]-.15)/.31)**2)
    if kind=='flat':
        a[paper]-=21.*(abs(z[paper])<.52)
    if kind=='ramp':
        a[paper]-=np.clip(z[paper]*4.,0.,20.)
    if kind=='shadow':
        a[paper]-=17.*np.exp(-.5*((z[paper]-1.)/1.3)**2)
    if kind=='pale':
        y,x=np.indices(a.shape)
        f=2.*np.pi/period
        a[paper]=(247.+8.*np.cos(x*f)*np.cos(y*f))[paper]
    return a,box,grid,contour,cov,truth,paper,pencil,z


def page(angle=55.,period=2.98,**kwargs):
    a,box,_,_,cov,truth,paper,_,z=example(angle,period,**kwargs)
    raw = np.rint(a*(1.-cov*box.override)).clip(0.,255.).astype('uint8')
    return Image.fromarray(raw).convert('RGB'),box,truth,paper,cov,z


def check(angle,period,polygon,kind):
    a,box,grid,contour,cov,truth,paper,pen,z = example(angle,period,polygon,kind)
    if kind=='close':
        # Lines cut the paper short on both sides. Peaks in the restored
        # paper between them are sparse and therefore easy to miss.
        a[paper]-=31.*np.exp(-.5*(z[paper]/.63)**2)
        y,x=np.indices(a.shape)
        a[paper&(z>1.1)&((x+2*y)%5<3)]-=15.
        a[paper&((z>3.35)|(z< -3.35))]=62.
    info={}
    b=paper_halo.refine(a,a,cov,grid,contour,info)
    diff=np.rint(a)!=np.rint(b)
    assert not diff[(cov<=0.)|~paper|(a<200.)].any()
    assert np.all(b>=a) and np.max(b)<=255.
    assert info.get('paper_halo_pixels',0)==diff.sum()
    if kind not in ('rim','close','ink'):
        assert not diff.any(),(angle,period,kind,diff.sum())
        return
    if kind=='ink':
        assert not diff[pen].any()
        return
    assert diff.any(),(angle,period,polygon,kind)
    assert abs(b[diff]-truth[diff]).mean()<.4*abs(a[diff]-truth[diff]).mean()
    write=np.zeros_like(cov)
    write[:,:97]=1.
    limited=paper_halo.refine(a,a,cov,grid,contour,{},write)
    assert np.array_equal(limited,np.where(write,b,a))
    # Never add an identical estimate twice when a corner was corrected.
    assert np.array_equal(b,paper_halo.refine(a,b,cov,grid,contour,{}))


def pipeline(angle,period):
    im,box,truth,paper,cov,z=page(angle=angle,period=period)
    def solve():
        out,info=repair.restore(im,[box],surface=surfaces.GRID,block_type='uniform')
        return np.asarray(out.convert('L'),float),info[0]
    with patch.object(paper_halo,'refine',side_effect=lambda ref,p,*args:p):
        before,old=solve()
    after,info=solve()
    diff=after!=before
    assert diff.sum()==info['paper_halo_pixels']>0
    assert not diff[(cov<=0.)|~paper].any()
    assert info['opacity_used']==old['opacity_used']==box.override
    errors=[abs(a[diff]-truth[diff]).mean() for a in (before,after)]
    print('Gray rim',angle,period,int(diff.sum()),np.round(errors,2))
    assert errors[1]<.25*errors[0]
    with patch.object(paper_halo,'finish',side_effect=AssertionError('unexpected halo pass')):
        for kind,mode in [('edge',surfaces.GRID),('uniform','flat'),('edge','flat')]:
            repair.restore(im,[box],surface=mode,block_type=kind)


def main():
    for angle,period in [(0.,2.98),(55.,2.98),(-67.,3.46),(18.,4.)]:
        for polygon in (False,True):
            for kind in ('rim','ink','clean','flat','line','step','ramp','shadow','pale','close'):
                check(angle,period,polygon,kind)
        pipeline(angle,period)
    print('Gray rims, narrow strips, polygons, clipping and control patches OK')


if __name__=='__main__':
    main()
