"""叠加网点的亮部衰减和连片深墨保护。只使用生成的几何灰阶信号。"""
from unittest.mock import patch
import numpy as np,cv2
import segment_rim,engine55,surfaces
from test_adaptive_screen import solve
import clean_beta as api
from PIL import Image
cv2.setNumThreads(1)
def sample(index=0,kind='loss'):
    rng=np.random.default_rng(12901+index)
    a,p=[(0.,3.44),(3.,3.82),(-26.,3.05),(48.,3.61),(79.,3.26),(-33.,4.1)][index%6]
    r=api.Region(93.,79.,118.,28.,a,override=.46)
    y,x=np.indices((158,186))
    def lattice(angle,period):
        c,s=np.cos(angle),np.sin(angle)
        xx=(x*c+y*s)/period+rng.random()
        yy=(y*c-x*s)/period+rng.random()
        return np.cos(2*np.pi*xx)*np.cos(2*np.pi*yy)
    ref=166.+4.*np.sin(x/44.)+142.*lattice(.06*(index//6),p)
    ref+=(74.+(index%3)*14.)*lattice(.27,1.16*p)
    sides,_,mask=engine55.geometry(x.shape,r.rect())
    d=np.minimum.reduce(sides)
    z=sides[2]
    ink=abs(x+.28*y-106)<1.25
    bump=np.exp(-.5*((z-.73)/.72)**2)
    if kind=='line':
        ref-=47.*np.exp(-.5*((z-.42)/.35)**2)
    if kind=='shadow':
        ref-=26.*bump
    if kind=='step':
        ref-=30.*(z>0.)
    ref=np.rint(np.clip(ref,0.,255.))
    ref[ink]=13.
    signal=ref.copy()
    if kind=='loss':
        signal*=1.-.26*bump*(~ink)
    if kind=='peak':
        signal-=bump*np.clip(1.45*(ref-112.),0.,71.)*(~ink)
    raw=signal*(1.-r.override*mask)+rng.normal(0.,1.65,ref.shape)
    im=Image.fromarray(np.rint(raw).clip(0,255).astype('uint8'))
    band=(z>=0.)&(z<2.)&(d==z)&~ink
    return im,r,ref,band,d,ink


def compare():
    for case in ('peak','loss','clean','line','step','shadow'):
        improved=0
        for i in (0,2,4,9,16,20):
            im,r,ref,band,d,ink=sample(i,case)
            with patch.object(segment_rim,'_mixed_estimate',return_value=None):
                old,_=solve(im,r,surfaces.GRID)
            new,_=solve(im,r,surfaces.GRID)
            changed=old!=new
            assert not changed[ink|(d< -1.45)|(d>=3.)].any()
            if case in ('clean','line','step','shadow'):
                assert not changed.any(),(case,i,int(changed.sum()))
            else:
                e,f=[np.abs(x-ref)[band].mean() for x in (old,new)]
                assert f<=e+1.e-6,(case,i,e,f)
                improved+=int(f<e)
        if case in ('peak','loss'):
            assert improved>=1,case
        print(case,improved,flush=True)


if __name__=='__main__':
    with np.errstate(invalid='raise',divide='raise'):
        compare()
    print('Mixed screens, clean bands and crossing ink OK',flush=True)
