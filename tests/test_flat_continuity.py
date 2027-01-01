"""Local curved fills, polygon branches and intentional tone changes."""
import numpy as np
from clean_beta import Region
import engine55, flat_gradient, inner_tone
from rim_geometry import Contour


def sample(angle,case,height=52.,noise=0.):
    y,x=np.indices((200,230))
    r=Region(115.,100.,160.,height,angle,override=.54)
    sides,_,coverage=engine55.geometry(x.shape,r.rect())
    d=np.minimum.reduce(sides)
    full=np.s_[0:200,0:230]
    u,v=sides[3]-r.w*.5,sides[0]-r.h*.5
    poly=None
    if case in ('polygon','concave'):
        # Different local slopes; the shorter right-hand leg cannot be
        # measured with only the two longest segments.
        bends=((-1.,-1.),(-.06,-.98),(.04,-.74),(1.,-.61),(1.,1.),
               (.05,.85),(-.11,1.),(-1.,1.))
        if case=='concave':
            bends=((-1.,-1.),(-.2,-1.),(-.2,.65),(.13,.65),(.13,-1.),
                   (1.,-1.),(1.,1.),(-1.,1.))
        poly=tuple(tuple(r.point(a,b)) for a,b in bends)
        d,coverage,_=inner_tone.geometry(poly,full)
    contour=Contour(y.shape,full,r.rect(),None,poly,d if poly else None)
    truth=184.+.08*u-.07*v-.014*v*v+.001*u*u
    if case=='bright':
        truth+=.028*v*v
    if case=='shadow':
        truth-=11.*np.exp(-.5*((v-10.)/18.)**2)
    if case=='step':
        truth+=np.where(u>10.,-27.,3.)
    if case=='plateau':
        truth-=np.where(d>0.,6.,0.)
    ink=abs(u-.34*v+26.)<1.5
    glint=abs(u+.23*v-54.)<.84
    shade=(u-35.)**2+v*v<7.**2
    truth[shade]=135.
    truth[ink]=36.
    truth[glint]=248.
    alpha=r.override
    affected=case in ('dark','bright','polygon','concave')
    error=(.015+.000023*u) if affected else 0.
    if case=='bright':
        error=-error
    source=truth*(1.-coverage*(alpha+error))
    if noise:
        source+=np.random.default_rng(332).normal(0.,noise,x.shape)
    raw=np.rint(source).clip(0.,255.)
    inverse=np.minimum(raw/(1.-alpha*coverage),255.)
    allowed=(coverage>0.)&(x!=118)
    report={}
    out=flat_gradient.refine(raw,inverse,coverage,d,alpha,contour,allowed,report)
    changed=out!=inverse
    assert report['flat_gradient_pixels']==changed.sum()
    assert not changed[~allowed|ink|glint|shade].any(),case
    if not affected:
        assert not changed.any(),(angle,case,changed.sum())
        return
    valid=(d>3.)&allowed&~(ink|glint|shade)
    results=[]
    for flank in (u< -18.,u>18.):
        check=valid&flank
        results.append([abs(z-truth)[check].mean() for z in (inverse,out)])
    return np.array(results)


from PIL import Image
import clean_beta, repair, algorithms, engine55, frame_edit, inner_tone
def integration(angle,case):
    y,x=np.indices((200,230))
    r=clean_beta.Region(115.,100.,160.,52.,angle,override=.54)
    sides,_,cov=engine55.geometry(x.shape,r.rect())
    u,v=sides[3]-r.w*.5,sides[0]-r.h*.5
    if case=='polygon':
     q=tuple(tuple(r.point(a,b)) for a,b in ((-1.,-1.),(-.06,-.98),(.04,-.74),(1.,-.61),(1.,1.),(.05,.85),(-.11,1.),(-1.,1.)))
     r=frame_edit.inner_shape(r,q)
     d,cov,_=inner_tone.geometry(q,np.s_[0:200,0:230])
    else:d=np.minimum.reduce(sides)
    truth=184.+.08*u-.07*v-.014*v*v+.001*u*u
    ink=abs(u-.34*v+26.)<1.5
    glint=abs(u+.23*v-54.)<.84
    shade=(u-35.)**2+v*v<7.**2
    truth[shade]=135.
    truth[ink]=36.
    truth[glint]=248.
    raw=np.rint(truth*(1.-cov*(.54+.015+.000023*u)))
    im=Image.fromarray(raw.clip(0,255).astype('uint8'))
    r=algorithms.set_override(r,'flat')
    out,(rep,)=repair.restore(im,[r],algorithm=algorithms.GRID)
    err=abs(np.asarray(out.convert('L'),float)-truth)
    mae=err[(d>3)&~(ink|glint|shade)].mean()
    assert rep['flat_gradient_pixels']>0 and mae<3.,(angle,case,mae)
    return mae


if __name__=='__main__':
    for kind in ('plain','polygon'):
        print(kind,'full pipeline MAE',np.round([integration(a,kind) for a in (0.,19.,52.,87.)],2))
    for case in ('dark','bright','polygon','concave'):
        errors=np.array([sample(a,case) for a in (0.,19.,52.,87.)])
        print(case,'left/right MAE',np.round(errors.mean(axis=0),2))
        assert np.all(errors[:,:,1]<errors[:,:,0]*.49),errors
    for case in ('clean','shadow','step','plateau'):
        for angle in (0.,8.,19.,33.,45.,52.,73.,87.,90.):
            sample(angle,case)
    for height in (11.,21.,47.):
        for angle in (0.,19.,52.,87.):
            sample(angle,'plateau',height,1.8)
    print('Local continuity, crossing ink, steps and shadows OK')
