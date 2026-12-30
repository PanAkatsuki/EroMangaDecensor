"""Stage tree, exact per-step replay, independent metering and weak-grid tests."""
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
import halftone_steps as h
from halftone_pipeline import GROUPS, PREVIEWS, OWNER, meter
import phase_strength
import pixel_inspector
import pixel_trace
import surfaces
import ui_locale
from test_step_preview import cases
from test_page_screen import page, solve
from test_pale_rim import make_page


def stages():
    assert len(GROUPS)==7 and len(OWNER)==sum(map(len,GROUPS.values()))==45
    assert all(h.STEPS[k][0]==g for k,g in OWNER.items())
    covered=set()
    for image,boxes in cases():
        t=pixel_trace.inspect(image,boxes,0,block_type='uniform',surface=surfaces.GRID)
        for g,steps in PREVIEWS.items():
            for lang in ('zh','en','ja'):
                with patch.object(ui_locale,'LANG',lang):
                    assert h.word(g) and all(h.details(t,g))
            if not t.ran[g]:
                assert not t.count(g) and t.pair(g) is None
                continue
            covered.add(g)
            delta=np.zeros(t.image.shape,dtype='int16')
            for k in steps:
                if k in t.history:
                    a,b=t.pair(k)
                    delta+=b.astype('int16')-a
            a,b=t.pair(g)
            assert np.array_equal(b.astype('int16')-a,np.clip(delta,-255,255)),g
            mask=np.any(delta!=0,axis=2)
            assert not np.any(mask & ~t.owned) and mask.sum()==t.count(g)
            if t.count(g):
                assert pixel_inspector.render(t,g,'weights') is not None
        if t.phase_weights is not None:
            assert (2,*t.shape)==t.phase_weights.shape
            assert not t.phase_weights[:,~t.owned].any()
            total=t.phase_weights.sum(axis=0)
            assert np.isfinite(total).all() and total.min()>=0 and total.max()<=1.00001
            assert np.count_nonzero(total)==t.facts['phase_weighted']
            assert pixel_inspector.render(t,'phase_strength','weights') is not None
    assert covered==set(PREVIEWS)
    print('All seven stages, signed net effects, phase weights and languages OK')


def metering():
    image,boxes,*_=page(3.44,'strong')
    boxes=tuple(replace(b,override=None,estimate=None) for b in boxes)
    def read(samples,regions=boxes):
        return meter(0,regions,['uniform']*3,[(s,n,0) for s,n in samples],independent=True)
    assert read([(.47,28),(.49,60),(.49,120)]).value==.47
    assert read([(.48,0),(.47,121),(.472,100)]).sources==2
    assert read([(.48,0),(.46,121),(.50,100)]).reason=='peer_conflict'
    assert read([(.48,0),(.47,121),(.472,100)],(boxes[0],boxes[0],replace(boxes[2],override=.47))).sources==0
    t=pixel_trace.inspect(image,boxes[:1],0,block_type='uniform',surface=surfaces.GRID)
    assert not t.facts['near'] and 'peer_meter' not in t.history
    print('No self reference or cross-box drift on reliable readings')


def weak_interior():
    errors=[]
    for p in (2.98,3.44,4.12):
        for halo in (0.,8.):
            im,items,truth,depth=make_page(p,halo)
            with patch.object(phase_strength,'verify_interior',return_value=None):
                prev,_=solve(im,items)
            out,reports=solve(im,items)
            assert reports[0].get('page_interior_verified')
            mask=np.zeros(out.shape,bool)
            mask[:,:truth.shape[1]]=depth>3.
            assert np.array_equal(prev[~mask],out[~mask])
            mae=[float(np.mean(abs(pic[mask]-truth[depth>3.]))) for pic in (prev,out)]
            assert mae[1]<.85*mae[0],mae
            errors.append(mae)
    print('Six weak grids, unchanged rim, interior MAE',np.round(np.mean(errors,axis=0),3))


if __name__=='__main__':
    cv2.setNumThreads(1)
    metering()
    stages()
    weak_interior()
