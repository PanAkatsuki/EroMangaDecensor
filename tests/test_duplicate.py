"""Duplicate a box with its settings, then edit, undo and reopen the draft."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import time
import tkinter as tk
from types import SimpleNamespace

import numpy as np

import clean_beta as api
import frame_edit as frames
from test_manual_pick import sheet


def geometry():
    size = (360, 270)
    original = api.Region(165, 100, 86, 16, angle=31, estimate=.43, score=.91,
                          origin='detected', override=.62, fine=False, edge_strength=64,
                          margin=3, previous_margin=1, blend_strength=71, line_strength=40,
                          surface_override='adaptive_paper', block_type_override='edge',
                          book_color=True, color_override=False)
    poly = frames.inner_shape(original, [original.point(a, b) for a,b in
                                       ((-1,-1),(1,-1),(1,1),(0,.6),(-1,1))])
    for box in (original, poly):
        copy = frames.duplicate(box, (box,), size)
        delta = copy.center() - box.center()
        assert abs(delta @ box.axes()[0]) < 1e-6
        assert delta @ box.axes()[1] > box.h
        assert copy == replace(box.adjust(x=copy.x, y=copy.y), origin='manual')
        np.testing.assert_allclose(np.asarray(copy.outline()) - box.outline(), np.tile(delta, (4,1)))
        np.testing.assert_allclose(np.asarray(frames.inner(copy)) - frames.inner(box),
                                   np.tile(delta, (len(frames.inner(box)),1)))
        assert copy.override == .62 and copy.estimate is None and copy.score is None
        assert box.score == .91 and box.estimate == .43
        other = frames.duplicate(box, (box, copy), size)
        assert (other.center()-box.center()) @ delta < 0
    near_edge = api.Region(120, 258, 80, 18, estimate=.44)
    copy = frames.duplicate(near_edge, (near_edge,), size)
    assert copy.y < near_edge.y and copy.estimate is None and copy.override is None
    assert copy.surface_override is copy.color_override is copy.block_type_override is None
    full = api.Region(180, 135, 360, 270)
    assert frames.duplicate(full, (full,), size) is None


def editor(folder):
    os.environ['MANGADECENSOR_PREFS_DIR'] = str(folder/'prefs')
    page = folder/'page.png'
    sheet().save(page)
    root = tk.Tk()
    root.attributes('-alpha', 0.)
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    ed = api.Editor(root)
    root.geometry('880x580')
    button = ed.buttons['duplicate']
    shortcut = SimpleNamespace(widget=ed.canvas, keysym='d', state=4)

    def wait():
        start = time.monotonic()
        while True:
            root.update()
            if errors:
                raise errors[0][1]
            if not (ed.busy or ed.live_job or ed.live_wait or ed.pending or ed.save_timer):
                return
            if time.monotonic()-start > 30:
                raise TimeoutError
            time.sleep(.01)

    try:
        root.update()
        assert str(button['state']) == 'disabled'
        ed.load(page)
        wait()
        ed.key(shortcut)
        assert not ed.regions
        box = api.Region(95, 56, 86, 14, override=.6, surface_override='flat')
        ed.commit((box,), 0)
        # Loading a v1 flat override pins its algorithm even if the book becomes color.
        box = replace(box, color_override=False)
        assert ed.regions == (box,)
        ed.switch('original')
        ed.key(shortcut)
        assert str(button['state']) == 'disabled' and ed.regions == (box,)
        ed.switch('edit')
        ed.select_target('inner')
        ed.drag = {'op':'move'}
        ed.key(shortcut)
        ed.drag = None
        assert ed.regions == (box,)
        ed.toggle_draw()
        button.invoke()
        assert ed.sel == 1 and ed.target == 'both' and not ed.draw
        assert ed.regions[0] == box and ed.regions[1].override == .6
        assert ed.list.curselection() == (2,)
        pair = ed.regions
        ed.history(False)
        assert ed.regions == (box,) and ed.sel == 0
        ed.history(True)
        assert ed.regions == pair and ed.sel == 1
        ed.select_target('outer')
        assert ed.key(shortcut) == 'break'
        assert ed.sel == 2 and ed.regions[:2] == pair and ed.target == 'both'
        ed.key(SimpleNamespace(widget=ed.canvas, keysym='Right', state=0))
        assert ed.regions[:2] == pair and ed.regions[2].x == box.x+1
        wait()
        saved = ed.regions
        assert ed.saved == saved and ed.regions in ed.results
        ed.load(page)
        wait()
        assert ed.regions == saved
        # On a crowded canvas, moving the selected copy must not drag the original.
        large = api.Region(180, 135, 320, 225)
        ed.commit((large,), 0)
        ed.duplicate()
        assert ed.sel == 1 and ed.regions[0] == large
        x, y = ed.screen(ed.regions[1].center())
        assert ed.hit(SimpleNamespace(x=x, y=y)) == ('move', 1)
        ed.commit((box,), 0)
        ed.zoom = 20.
        ed.origin = ed.size()*.5-ed.zoom*box.center()
        ed.duplicate()
        p = ed.screen(ed.regions[1].center())
        assert ed.zoom == 20. and np.all(p >= 0) and np.all(p < ed.size())
        wait()
    finally:
        root.destroy()


if __name__ == '__main__':
    geometry()
    with tempfile.TemporaryDirectory() as tmp:
        editor(Path(tmp))
    print('Duplicate box geometry, settings, button, shortcut, undo, preview and drafts OK')
