"""真实轮廓初始反算。仅生成有已知底稿的灰阶网纹。"""
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
import clean_beta as api
import edge_bands, engine55, frame_edit, initial_edge, inner_tone, polyshape, repair, surfaces
from test_adaptive_screen import solve

SHAPES=(
    ((-1.,-1.),(1.,-.72),(-.42,1.)),
    ((-1.,-.83),(.83,-1.),(1.,1.),(-.91,.71)),
    ((-1.,-.82),(.62,-1.),(1.,.1),(.84,1.),(-1.,.7)),
    ((-1.,-1.),(-.24,-.82),(-.2,.15),(.28,.15),(.3,-.96),(1.,-.81),(.94,1.),(-.95,.89)),
    ((-1.,-1.),(-.51,-.7),(-.28,-.97),(.54,-.96),(.57,-.37),(1.,-.46),
     (.87,.87),(.34,1.),(-.12,.42),(-1.,.92)),
)


def sample(i,case='rim',shape=None):
    rng=np.random.default_rng(43351+i)
    p=rng.uniform(2.94,4.32)
    a=rng.uniform(-34.,34.) if i%3 else 0.
    r=api.Region(123.+rng.random(),110.+rng.random(),176.,96.,a,override=rng.uniform(.39,.62))
    q=tuple(tuple(r.point(*pt)) for pt in (shape or SHAPES[i%len(SHAPES)]))
    assert polyshape.valid(q)
    r=frame_edit.inner_shape(r,q)
    y,x=np.indices((220,246))
    twist=rng.uniform(-.16,.16)
    u=(x*np.cos(twist)+y*np.sin(twist))/p+rng.random()
    v=(y*np.cos(twist)-x*np.sin(twist))/p+rng.random()
    tone=173.+7.*np.sin(x/61.)+5.*np.cos(y/41.)
    d=inner_tone.geometry(q,np.s_[0:220,0:246])[0].astype('d')
    z=d-rng.uniform(-.13,.16)
    mask=engine55.cdf(z/rng.uniform(.32,.54))
    shoulder=np.exp(-.5*((z-rng.uniform(.54,1.09))/rng.uniform(.42,.69))**2)
    ink=abs(x-.26*y-75.)<1.05
    latent=tone+178.*np.cos(2*np.pi*u)*np.cos(2*np.pi*v)
    if case=='rim':
        mask+=rng.uniform(.12,.21)*shoulder-.083*np.exp(-.5*((z+.87)/.49)**2)
    elif case=='step':
        latent-=27.*(z>0.)
    elif case=='shadow':
        latent-=22.*shoulder
    elif case=='line':
        latent-=52.*np.exp(-.5*((z-.5)/.34)**2)
    latent[ink]=13.
    truth=np.rint(np.clip(latent,0.,255.))
    raw=np.rint(latent*(1.-r.override*mask)+rng.normal(0.,1.2,d.shape)).clip(0.,255.)
    return Image.fromarray(raw.astype('uint8')),r,truth,d,ink


def pair(i,case='rim'):
    im,r,truth,d,ink=sample(i,case)
    with patch.object(initial_edge,'calibrate',side_effect=lambda raw,mask,inv,*args:inv):
        before,old=solve(im,r,surfaces.GRID)
    after,info=solve(im,r,surfaces.GRID)
    assert old['opacity_used']==info['opacity_used']
    changed=after!=before
    assert np.all(after>=before)
    assert not changed[ink|(d<-.43)|(d>=2.23)].any()
    assert changed.sum()==info.get('initial_edge_selected',0)
    mid=(d>=0.)&(d<2.)&~ink
    err=[abs(pic-truth)[mid].mean() for pic in (before,after)]
    return err,info

def known():
    for i in (0,1,2,8,9):
        err,info=pair(i)
        assert info['initial_edge_selected']>0 and err[1]<err[0],(i,err)
    for case in ('shadow','line','step','normal'):
        err,info=pair(8,case)
        assert err[1]==err[0] and not info.get('initial_edge_selected'),(case,err)


def contour():
    im,r,_,d,_=sample(8)
    q=r.inner_vertices
    result,info=solve(im,r,surfaces.GRID)
    assert info['initial_edge_selected']>0
    for alternate in (q[::-1],q[4:]+q[:4],q[:1]+(tuple(np.mean(q[:2],axis=0)),)+q[1:]):
        assert np.array_equal(solve(im,replace(r,inner_vertices=alternate),surfaces.GRID)[0],result)
    clip=replace(r,vertices=((0.,0.),(120.,0.),(120.,220.),(0.,220.)))
    limited,_=solve(im,clip,surfaces.GRID)
    assert np.array_equal(limited[:,:120],result[:,:120])
    assert np.array_equal(limited[:,120:],np.asarray(im)[:,120:])
    twice,_=repair.restore(im,[r,r],block_type='uniform',surface=surfaces.GRID)
    assert np.array_equal(twice.convert('L'),result)
    with patch.object(initial_edge,'calibrate',side_effect=lambda raw,mask,inv,*args:inv):
        original,_=solve(im,r,surfaces.GRID)
    # 至少一处补偿应落在远离旧矩形的实际边上。
    ref=tuple(tuple(r.point(x,y)) for x,y in frame_edit.CORNERS)
    dist=inner_tone.geometry(ref,np.s_[0:220,0:246])[0]
    assert np.any((original!=result)&(abs(dist)>5.)&(abs(d)<2.23))
    fallback=replace(r,override=0.)
    assert np.array_equal(solve(im,fallback,surfaces.GRID)[0],im)


def geometry():
    # 长边中央有一个仅 8 像素高的窄区，两端仍能独立提供参照。
    q=((0.,0.),(190.,0.),(190.,26.),(119.,26.),(119.,8.),(66.,8.),(66.,26.),(0.,26.))
    assert list(edge_bands.clear_runs(q,0))==[(0.,66.),(119.,190.)]
    assert not list(edge_bands.clear_runs(q,4))
    assert not polyshape.valid(((1.,1.),(8.,9.),(7.,1.),(1.,8.)))
    im,r,*_=sample(2)
    for n in (3,4,5,9,16,32,64):
        a=2.*np.pi*np.arange(n)/n
        q=tuple(tuple(r.point(x,y)) for x,y in zip(np.cos(a),np.sin(a)))
        item=frame_edit.inner_shape(r,q)
        assert frame_edit.usable(item,im.size)
        if n==64:
            out,info=solve(im,item,surfaces.GRID)
            assert info['rim_sides']==n and not info.get('initial_edge_selected')
            assert out.shape==np.asarray(im).shape


def partitions():
    # 同一份观测跨三个计算块。块边不得产生额外的长边或不同的相位坐标。
    from types import SimpleNamespace
    from rim_geometry import Contour
    grid=SimpleNamespace(period=3.3)
    width=960
    shape=(80,width)
    q=((15.,15.),(941.,11.),(944.,68.),(14.,65.))
    sample_map=np.arange(np.prod(shape),dtype=float).reshape(shape)
    def pack(step):
        initial=edge_bands.Polygon(q,.45,grid)
        for x in range(0,width,step):
            box=np.s_[0:80,max(0,x-28):min(width,x+step+28)]
            j=x-box[1].start
            keep=np.s_[0:80,j:j+min(step,width-x)]
            rel=tuple((a-box[1].start,b) for a,b in q)
            obs=sample_map[box]
            valid=np.s_[0:80,0:obs.shape[1]]
            dist=inner_tone.geometry(q,box)[0]
            c=Contour(obs.shape,valid,None,grid,rel,dist)
            initial.collect(c,box,keep,obs,obs,obs,obs,obs)
        bands,parts=initial.packed()
        assert len(bands)==4
        table=np.vstack(parts)
        assert len(np.unique(table[:,4]))==len(table)
        return table
    a=pack(width)
    assert np.array_equal(a,pack(384))


if __name__=='__main__':
    cv2.setNumThreads(1)
    with np.errstate(invalid='raise',divide='raise'):
        geometry()
        partitions()
        contour()
        known()
    print('Polygon initial inversion, concavity, winding, partitions, clipping and ink OK',flush=True)
