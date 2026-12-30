"""Functional coverage for the two local context votes, independent of the user's files."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import bar_context as bc
import auto_select
import clean_beta as app
from context_cases import cases, matches


def geometry():
    parallel = np.array([[240, 100+24*i, 98, 10, 0, .91, 0] for i in range(6)], 'f')
    assert not bc.lattice(parallel,6).any()
    cross = parallel.copy()
    cross[:,0] = parallel[:,1]+60
    cross[:,1] = 145
    cross[:,4] = 90
    grid = np.vstack([parallel,cross])
    assert bc.lattice(grid,len(grid)).all()
    grid[6:,0] += 900
    assert not bc.lattice(grid,len(grid)).any()
    gray = np.full((360,520), 254, np.uint8)
    assert not len(bc.islands(gray,115))
    for _,y,*_ in parallel:
        gray[int(y)-5:int(y)+5,191:289] = 115
    rows,level = bc.pool(gray,parallel,[],[],[],115)
    assert len(rows)==len(parallel)
    x = bc.descriptors(gray,rows,6,level)
    assert x.shape==(6,113) and np.isfinite(x).all()
    for trees in bc.model():
        assert np.isfinite(trees).all() and trees.shape[2]==3
        assert trees[:,:,0].max()<113
    print('Grid vs separated strips, finite features and both model heads OK')


def guard_paths():
    # Reuse a book's measurement only when the editor belongs to this session.
    folder = Path('demo')
    window = SimpleNamespace(sid=3,source=folder,scan_prefs={'scan_level':94})
    ed = SimpleNamespace(batch_window=window,batch_page=None,path=folder/'page.png',sid=3)
    assert app.Editor.scan_level(ed)==94
    ed.sid=4
    assert app.Editor.scan_level(ed) is None
    ed.batch_page=(SimpleNamespace(book_level=122),7)
    assert app.Editor.scan_level(ed)==122
    ed.batch_page=(SimpleNamespace(draft=True,window=window),9)
    assert app.Editor.scan_level(ed)==94
    _,im,_=next(cases(1,kinds=('parallel',)))
    with patch.object(bc,'model',side_effect=AssertionError('Color and thumbnails must bypass context')):
        auto_select.scan(im.resize((250,280)),(),app.Region)
        auto_select.scan(im,(),app.Region,use_context=False)
    print('Session isolation and non-monochrome paths OK')


def routing():
    # A genuine parallel pair, a dark glyph, a pending item and a weak
    # proposal. Given equal votes, reserving a new box is more conservative.
    r=np.array([[185,60+i*50,95,20,0,.86,0] for i in range(5)],'f')
    x=np.zeros((5,113),'f')
    x[:,2]=.02
    x[:,61]=.9
    x[:,63:66]=[125,24,18]
    x[:,71]=.18
    x[:,73]=.56
    x[:,77]=.61
    x[2,[63,64,65,67,71]]=[27.,4.,5.,.79,0.]
    r[2,5]=.74
    vote=np.array([.95,.97,.013,.67,.61])
    active,pending=bc.decide(r,x,3,1,vote,False)
    assert active.tolist()==[True,True,False,False,False]
    assert pending.tolist()==[False,False,False,True,False]
    # A weak original must not start a chain of additional admissions.
    active,_=bc.decide(r[3:],x[3:],0,0,vote[3:],True)
    assert not active.any()
    vote[-1]=.991
    active,_=bc.decide(r[3:],x[3:],0,0,vote[3:],True)
    assert active.tolist()==[False,True]
    print('Separate confirmation, reserve and pending decisions OK')


def end_to_end():
    positives=hits=extras=0
    for kind,im,truth in cases(1):
        active,held=auto_select.scan(im,(),app.Region)
        found=len(matches(active,truth))
        extras+=len(active)-found
        hits+=found
        positives+=len(truth)
        assert all(not auto_select.duplicate(r,p) for r,_ in held for p in active)
        if kind=='parallel':
            assert found>=len(truth)-1
            existing=active[0].adjust(override=.37)
            new,_=auto_select.scan(im,(existing,),app.Region)
            assert all(not auto_select.duplicate(existing,p) for p in new)
            assert existing.override==.37 and existing.origin=='edited'
    print('Synthetic geometry, true detections',hits,'of',positives,'false positives',extras)
    assert hits>=positives-2 and extras<=18


if __name__=='__main__':
    cv2.setNumThreads(1)
    geometry()
    guard_paths()
    routing()
    end_to_end()
