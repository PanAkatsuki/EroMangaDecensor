"""Cross-check every diagnostic stage against deterministic examples and final RGB."""
from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image

import halftone_steps as stages
import pixel_trace
import surfaces
import ui_locale
from test_pixel_inspector import small,mixed,page,polygon,cast_page,rim
from test_page_screen import page as peers
from test_phase_regular import example
from test_paired_rim import page as paired
from test_narrow_screen import page as narrow
from test_small_tone import fixture
from test_narrow_tone import strip


def cases():
    from test_line_screen import sample as line_sample
    image,box,*_=line_sample()
    yield image,(box,)
    from test_balance_rim import pipeline as paired_edges
    im,box=paired_edges()
    yield im,(box,)
    from test_tone_rim import pipeline
    im,box=pipeline()
    yield im,(box,)
    for make in (small,mixed,lambda:page(kind='speck'),lambda:page(kind='mottled'),
                 cast_page,rim,lambda:polygon(0),lambda:polygon(3),
                 lambda:peers(2.98),lambda:example(4.,1,noise=7,extra=24),
                 paired,lambda:narrow(radius=15.,angle=-25.),fixture):
        image,boxes,*_=make()
        yield image,boxes if isinstance(boxes,(list,tuple)) else (boxes,)
    # A genuine peer fallback needs other boxes and no local reading.
    im,boxes,d,truth=peers(3.44,pattern='strong')
    data=np.array(im)
    data[:,:truth.shape[1]]=72
    yield Image.fromarray(data),tuple(replace(r,estimate=None,override=None) for r in boxes)
    im,boxes,*_=small()
    yield im,(replace(boxes[0],override=0.),)
    yield im,(*boxes,replace(boxes[0],x=boxes[0].x+8.))
    f,*_=strip(angle=15.,kind='mixed',opacity=.495)
    yield Image.fromarray(f.raw.astype('uint8')).convert('RGB'),(f.box,)


def check():
    cv2.setNumThreads(1)
    seen=set()
    assert [key for group in stages.GROUPS.values() for key in group]==list(stages.MODULES[:-1])
    for im,boxes in cases():
        t=pixel_trace.inspect(im,boxes,0,block_type='uniform',surface=surfaces.GRID)
        for lang in ('zh','ja','en'):
            with patch.object(ui_locale,'LANG',lang):
                for name in stages.MODULES:
                    assert stages.word(name) and all(stages.details(t,name))
        previous=t.original
        for name in t.history:
            a,b=t.pair(name)
            assert np.array_equal(previous,a),name
            changed=np.flatnonzero(np.any(a!=b,axis=2))
            assert t.owned.ravel()[changed].all()
            if name in t.checks:
                assert len(changed)==0,name
            layer=t.layers.get(name)
            if layer is not None:
                assert np.isin(changed,layer.indices).all(),name
            previous=b
            seen.add(name)
        for missing in set(stages.MODULES)-set(t.history)-{'final'}:
            assert t.pair(missing) is None
            assert stages.status(t,missing)=='off'
        first,last=t.pair('final')
        assert np.array_equal(first,t.original)
        assert np.array_equal(previous,last)
        assert np.array_equal(last[t.owned],t.image[t.owned])
        assert np.array_equal(last[~t.owned],first[~t.owned])
        if t.report.get('narrow_tone'):
            assert t.facts['votes']>=2 and t.facts['samples']==0
            assert stages.status(t,'narrow_meter')=='analysis'
            assert t.reasons['noisy']=='geometry'
        if t.report.get('phase_match_period_px'):
            assert sum(v.get('accepted',False) for v in t.facts['trials'])==1
    assert seen==set(stages.MODULES)-{'final'},set(stages.MODULES)-seen
    print(len(seen),'steps, three languages, overlap ownership and exact final RGB OK')


if __name__=='__main__':
    check()
