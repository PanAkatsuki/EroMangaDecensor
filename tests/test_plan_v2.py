"""Three-way dispatch, migration, diagnostic parity and deferred writes."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json

import cv2
import numpy as np
from PIL import Image
import algorithms as algo
import annotations
import bookmode
import clean_beta as app
import halftone_steps as steps
import pixel_trace
import repair
import texture_commit
import ui_locale
from test_flat_v2 import sample as flat
from test_phase_gaps import sample as screen
from test_color_v2 import fixture as color


def mixed():
    result=Image.new('RGB',(780,300),'white')
    boxes=[]
    for i,generate in enumerate((flat,screen,color)):
        im,b,*_=generate()
        result.paste(im,(i*260,0))
        b=replace(b,x=b.x+i*260)
        boxes.append(algo.set_override(b,(algo.FLAT,None,algo.COLOR)[i]))
    return result,tuple(boxes)


def test_mixed():
    im,boxes=mixed()
    out,notes=repair.restore(im,boxes,algorithm='halftone')
    assert notes[0]['v2_algorithm']=='flat' and notes[0]['flat_smooth_pixels']
    assert notes[1]['phase_gap_pixels']>0 and not notes[1].get('flat_smooth_pixels')
    assert notes[2]['algorithm']=='color'
    for i,b in enumerate(boxes):
        trace=pixel_trace.inspect(im,boxes,i,algorithm=algo.GRID)
        assert np.array_equal(trace.image,np.array(out)[trace.region])
        assert trace.flat==(i==0) and trace.color==(i==2)
        for lang in ('en','zh','ja'):
            with patch.object(ui_locale,'LANG',lang):
                for group in (*trace.groups,*trace.owner,'final'):
                    assert steps.word(group) and all(steps.details(trace,group)),group
    with TemporaryDirectory() as d:
        root=Path(d)
        im.save(root/'page.png')
        folder,_=app.save(root/'page.png',im,boxes,root/'result',fmt='png',surface=algo.GRID)
        data=json.loads((folder/'detections.json').read_text('utf8'))
        assert data['plan']==algo.GRID
        assert [row['plan_override'] for row in data['detections']]==[algo.FLAT,None,algo.COLOR]
        assert app.decode_marks(data,im.size)==boxes
        with Image.open(folder/'clean.png') as pic:
            assert np.array_equal(pic,out)
    print('Mixed flat, screen and color export and three-locale replay OK')


def test_legacy():
    im,b,*_=flat()
    inside=tuple(tuple(b.point(*p)) for p in [(-1,-1),(.6,-1),(1,.2),(.8,1),(-1,1)])
    b=replace(b,independent=True,inner_vertices=inside,vertices=b.outline(),
              block_type_override='edge',override=.43)
    for old_color in (True,False):
        legacy=[replace(b,book_color=old_color,color_override=c,surface_override=s)
                for c,s in ((None,None),(False,None),(True,None),(None,'flat'),(False,'screen'))]
        doc=annotations.snapshot(app,im,legacy,(),'sha')
        doc.update(version='EroMangaDecensor v1.1',surface=algo.GRID)
        restored=app.decode_marks(doc,im.size)
        for target in algo.KEYS:
            bound=algo.bind(restored,'flat',target==algo.COLOR)
            modes=[algo.effective(r,target) for r in bound]
            assert modes==[target,algo.GRID,algo.COLOR,target if old_color else algo.FLAT,algo.GRID],modes
            for r in bound:
                assert r.inner_vertices==inside and r.vertices==b.vertices
                assert r.override==.43 and r.angle==b.angle and r.block_type_override=='edge'
        explicit=bookmode.bind_color(restored,not old_color)
        if not old_color:assert algo.effective(explicit[3],algo.COLOR)==algo.FLAT
        assert algo.set_override(restored[1],None).color_override is None
    print('Legacy color exceptions, geometry, edge hints and opacity OK')


def test_arbitration():
    base=np.full((2,6),148.)
    pixels=base.copy()
    pixels[0,0]=155.
    pos=(np.zeros(5,int),np.arange(5))
    extra=np.array([4.,8.,-2.,4.,0.])
    gap=(np.zeros(5,int),np.arange(1,6))
    frame=SimpleNamespace(report={},interior_updates=[(pos,extra),(pos,np.array([5.,6.,1.,4.,0.]))],
                          gap_updates=[(gap,base[gap],np.full(5,.5),np.full(5,8.))])
    out=texture_commit.commit(frame,base,pixels)
    assert out[0].tolist()==[155.,154.,148.,152.,152.,152.]
    assert frame.report['phase_protected_pixels']==2
    assert frame.report['phase_regular_pixels']==2 and frame.report['phase_gap_pixels']==2
    print('No duplicate edits, preceding ownership and conflicting proposals OK')


if __name__=='__main__':
    cv2.setNumThreads(1)
    test_mixed()
    test_legacy()
    test_arbitration()
