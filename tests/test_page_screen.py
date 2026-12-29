"""Page-based recovery of a weak screen, plus controls for unrelated textures."""
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
import adaptive_screen as spectral
import clean_beta
import engine55
import page_screen
import repair
import surfaces

def tile(index=0, period=2.98, pattern='dots', size=25, angle=22, seed=35):
    y,x = np.mgrid[:164,:204]
    r=clean_beta.Region(102,82,72,22,angle,estimate=.47,override=.47)
    sides,_,mask=engine55.geometry(x.shape,r.rect())
    depth=np.minimum.reduce(sides)
    u,v=x*2*np.pi/period+.4,y*2*np.pi/period-.3
    signal=np.cos(u)*np.cos(v)
    true=161+58*signal
    if pattern!='strong':
        true=245+7.5*signal
        if pattern=='line':
            true=np.where(depth>0,240+9*np.cos(u+v),true)
        if pattern=='white':
            true=np.where(depth>0,255.,true)
        if pattern=='flat':
            true=np.where(depth>0,240.,true)
        outside=(abs(y-82)>size)|(abs(x-102)>50)
        true=np.where(outside & (depth < -4.),np.where((x+2*y)%17<3,98.,246.),true)
    rng=np.random.default_rng(seed)
    raw=true*(1.-.47*mask)
    raw+=rng.normal(size=raw.shape)*(1.8+2.4*mask)
    return np.rint(raw.clip(0,255)).astype('uint8'),replace(r,x=r.x+index*x.shape[1]),depth,true


def page(period,pattern='dots',references=None,size=35,angle=22,seed=35):
    if references is None:
        references=(period,period)
    tiles=[tile(0,period,pattern,size,angle,seed)]
    tiles.extend(tile(i,p,'strong') for i,p in enumerate(references,1))
    im=Image.fromarray(np.hstack([t[0] for t in tiles])).convert('RGB')
    return im,tuple(t[1] for t in tiles),tiles[0][2],tiles[0][3]

def solve(im,items):
    im,stats=repair.restore(im,items,surface=surfaces.GRID,block_type='uniform')
    return np.array(im.convert('L'),float),stats

# Isolate the original multi-peer vote from the independent phase check.
@patch('phase_match.refine', new=lambda frame,before,pixels,*args:pixels)
def compare(data):
    im,items,depth,truth=data
    with patch.object(page_screen,'confirm',return_value=None):
        old,prev=solve(im,items)
    out,new=solve(im,items)
    assert np.array_equal(out[:,truth.shape[1]:],old[:,truth.shape[1]:])
    assert new[1:]==prev[1:]
    valid=depth>3
    errors=[float(abs(a[:,:truth.shape[1]]-truth)[valid].mean()) for a in (old,out)]
    return new[0],prev[0],errors

def main():
    cv2.setNumThreads(1)
    for p in (2.98,3.44,4.12):
        a,b,errors=compare(page(p))
        assert b['period_fallback'] and a['page_screen_peers']==2
        assert 0.<a['page_screen_weight']<1. and a['phase_pixels']>0
        assert abs(a['period_px']-p)<.02 and errors[1]<.7*errors[0]
        print('Weak grid',p,'MAE',np.round(errors,3))
    for kind in ('white','line','flat','strong'):
        a,b,errors=compare(page(3.44,kind))
        assert a==b and errors[0]==errors[1] and 'page_screen_peers' not in a
    for refs in ((),(3.44,),(3.44,4.),(4.,4.),(3.44,3.44,4.,4.)):
        a,b,errors=compare(page(3.44,references=refs))
        assert a==b and 'page_screen_peers' not in a
    im,items,depth,truth=page(3.44)
    x,stats=solve(im,items)
    reverse,stats2=solve(im,items[::-1])
    assert np.array_equal(x,reverse) and stats==stats2[::-1]
    for attr in (dict(surface_override='flat'),dict(block_type_override='edge'),
                 dict(override=0.),dict(color_override=True)):
        boxes=(replace(items[0],**attr),*items[1:])
        _,info=solve(im,boxes)
        assert 'page_screen_peers' not in info[0]
    for ref in (items[1],replace(items[1],x=items[1].x+.15),replace(items[2],override=0.),
                replace(items[2],surface_override='flat')):
        _,info=solve(im,(*items[:2],ref))
        assert 'page_screen_peers' not in info[0]
    manual=(replace(items[0],override=.43),*items[1:])
    _,info=solve(im,manual)
    assert info[0]['opacity_used']==.43
    print('Flat, white, single direction, mixed grids, order, duplicate sources and overrides OK')


if __name__=='__main__':
    main()
