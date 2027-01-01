"""Exercise page-local selection and batch property edits in the Tk editor."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import time
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import algorithms
import clean_beta as api
import frame_edit as frames
from test_manual_pick import sheet


def run(folder):
    pages = (folder/'one.png', folder/'two.png')
    for page in pages:
        sheet().save(page)
    original = [p.read_bytes() for p in pages]
    root = tk.Tk()
    root.attributes('-alpha', 0.)
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args[1])
    ed = api.Editor(root)
    root.geometry('1100x720')
    clock = 1000
    ctrl, shift = 4, 1

    def wait():
        end = time.monotonic() + 30
        while True:
            root.update()
            if errors:
                raise errors[0]
            if not (ed.busy or ed.live_job or ed.live_wait or ed.pending or ed.save_timer):
                return
            if time.monotonic() > end:
                raise TimeoutError
            time.sleep(.01)

    def click(widget, x, y, state, dx=0, dy=0):
        nonlocal clock
        clock += 1000  # Avoid a double click when toggling the same box.
        widget.event_generate('<ButtonPress-1>', x=round(x), y=round(y), time=clock, state=state)
        if dx or dy:
            widget.event_generate('<B1-Motion>', x=round(x)+dx, y=round(y)+dy, time=clock+10)
        widget.event_generate('<ButtonRelease-1>', x=round(x)+dx, y=round(y)+dy,
                              time=clock+20, state=state)
        root.update()
        if errors:
            raise errors[0]

    def key(name, state=0):
        assert ed.key(SimpleNamespace(widget=ed.canvas, keysym=name, state=state)) == 'break'

    def box(i, state=0):
        click(ed.canvas, *ed.screen(ed.regions[i].center()), state)

    def row(i, state=0):
        # Row zero is the whole-page view, not an editable box.
        ed.list.see(i+1)
        root.update_idletasks()
        x, y, w, h = ed.list.bbox(i+1)
        click(ed.list, x+5, y+h//2, state)

    def selected(*indices):
        assert ed.selected_indices() == indices, (ed.selected_indices(), indices)
        assert ed.sel in indices if indices else ed.sel is None
        if indices:
            assert ed.list.curselection() == tuple(i+1 for i in indices), ed.list.curselection()

    def check_undo(before, after):
        assert ed.regions == after
        ed.history(False)
        assert ed.regions == before
        ed.history(True)
        assert ed.regions == after

    def check_move(before, delta):
        selected(0, 1)
        for initial, moved in zip(before[:2], ed.regions[:2]):
            for target in ('outer', 'inner'):
                expected = np.asarray(frames.points(initial, target)) + delta
                np.testing.assert_allclose(frames.points(moved, target), expected, atol=1e-7)
        assert ed.regions[2:] == before[2:]
        key('z', ctrl)
        selected(0, 1)
        assert ed.regions == before and ed.sel == 1

    try:
        root.update()
        ed.load(pages[0])
        wait()
        assert ed.buttons['select_all']['state'] == ed.buttons['apply_page']['state'] == 'disabled'
        ed.select_all_boxes()
        selected()
        poly = api.Region(249, 127, 87, 14, angle=7, override=.33)
        poly = frames.inner_shape(poly, [poly.point(a, b) for a, b in
                                        ((-1,-1), (1,-1), (1,1), (0,.6), (-1,1))])
        ed.commit((api.Region(95, 56, 86, 14, override=.61, estimate=.43, surface_override='flat'),
                   replace(poly, estimate=.48, score=.84, origin='detected'),
                   api.Region(90, 181, 50, 20, angle=-13, estimate=.52),
                   api.Region(252, 218, 65, 12, estimate=.39)), 0)
        ed.fit()
        wait()
        before = ed.regions
        book = ed.algorithm
        box(0)
        box(2, ctrl)
        selected(0, 2)
        box(2, ctrl)
        selected(0)
        box(2, shift)
        selected(0, 1, 2)
        box(0)
        selected(0)
        box(1, ctrl)
        selected(0, 1)
        # Dragging a secondary member moves both outlines, including the polygon.
        ed.select_target('both')
        delta = np.array((12, 8))/ed.zoom
        click(ed.canvas, *ed.screen(before[0].center()), 0, 12, 8)
        check_move(before, delta)
        # Clamp the group once at the page boundary, keeping the gap intact.
        dx = ed.im.width - max(frames.span(r)[1][0] for r in before[:2])
        click(ed.canvas, *ed.screen(before[0].center()), 0, round(ed.zoom*(dx+30)), 0)
        check_move(before, (dx, 0))
        key('Right')
        check_move(before, (1, 0))
        key('Up', shift)
        check_move(before, (0, -.1))
        row(1)
        selected(1)
        row(3, ctrl)
        selected(1, 3)
        row(3, ctrl)
        selected(1)
        row(0)
        row(2, shift)
        selected(0, 1, 2)
        key('a', ctrl)
        selected(0, 1, 2, 3)
        assert ed.regions == before

        # A single slider drag can emit many writes but is one undo step.
        depth = len(ed.undo)
        ed.slider_begin(None)
        for pct in (50., 30., 0.):
            ed.alpha.set(pct)
        ed.slider_end(None)
        assert all(r.override == 0. for r in ed.regions)
        assert len(ed.undo) == depth+1
        key('z', ctrl)
        selected(0, 1, 2, 3)
        assert ed.regions == before

        row(0)
        row(2, ctrl)
        ed.choose_region_surface(algorithms.GRID)
        grid = tuple(algorithms.set_override(r, algorithms.GRID) if i in (0, 2) else r
                     for i, r in enumerate(before))
        selected(0, 2)
        check_undo(before, grid)
        selected(0, 2)
        ed.opacity(.57)
        manual = tuple(replace(r, override=.57) if i in (0, 2) else r
                       for i, r in enumerate(grid))
        check_undo(grid, manual)
        selected(0, 2)
        ed.delete()
        check_undo(manual, (manual[1], manual[3]))
        key('z', ctrl)
        selected(0, 2)

        # Apply only the primary box's settings, even with a mixed selection.
        row(1)
        row(0, ctrl)
        selected(0, 1)
        assert ed.sel == 0
        held = ((api.Region(310, 58, 24, 10), 'check'),)
        ed.withheld = held
        ed.buttons['apply_page'].invoke()
        page = tuple(replace(algorithms.set_override(r, algorithms.GRID), override=.57)
                     for r in manual)
        check_undo(manual, page)
        depth = len(ed.undo)
        ed.apply_page_properties()
        assert len(ed.undo) == depth and ed.regions == page

        # Following the book and using automatic opacity are also copyable.
        row(3)
        ed.choose_region_surface(None)
        ed.opacity(None)
        auto_source = ed.regions
        ed.switch('original')
        assert ed.buttons['apply_page']['state'] == 'disabled'
        ed.apply_page_properties()
        assert ed.regions == auto_source
        ed.switch('edit')
        row(3)
        ed.apply_page_properties()
        auto = tuple(replace(algorithms.set_override(r, None), override=None) for r in page)
        check_undo(auto_source, auto)
        assert ed.algorithm == book and ed.withheld == held
        wait()
        assert ed.saved == auto
        ed.buttons['select_all'].invoke()
        selected(0, 1, 2, 3)
        ed.load(pages[1])
        wait()
        selected()
        assert not ed.regions and not ed.undo
        ed.load(pages[0])
        wait()
        assert len(ed.regions) == 4
        assert all(algorithms.override(r, ed.surface) is None and r.override is None
                   for r in ed.regions)
        assert [p.read_bytes() for p in pages] == original
    finally:
        root.destroy()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ, MANGADECENSOR_PREFS_DIR=str(Path(tmp)/'prefs')), \
             patch.object(api.messagebox, 'showerror', side_effect=AssertionError):
            run(Path(tmp))
    print('Box multi-selection, batch edits, page settings, history and drafts OK')
