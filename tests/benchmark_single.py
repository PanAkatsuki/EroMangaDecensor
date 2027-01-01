"""Independent Flat single-edge checks. Set PYTHONPATH to the selected src.
Run from any directory. Synthetic numerical fixtures only. Optional --detail
prints every case, --auto leaves opacity up to the solver.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
from time import perf_counter
from itertools import product

import numpy as np
import cv2
from PIL import Image

from clean_beta import Region
import repair
import app_info
import engine55
import inner_tone

# Width, thickness, normalized polygon defining the upper side first.
SHAPES = {
    'rect': (91., 25., None),
    'thin': (101., 6.5, None),
    'poly': (99., 33., ((-.86, -.56), (.92, -.97), (1., .82),
                        (.47, .70), (.05, .98), (-.91, .98), (-.96, -.07))),
}
SCENES = ('flat', 'gradient', 'gray-step', 'cross-ink', 'pale-pen', 'dark')
ANGLES = ((0., .54), (26.4, .635), (-57.5, .49))
SHAPE = (150, 160)


def make(shape, angle, opacity, auto):
    w, h, poly = SHAPES[shape]
    box = Region(79.73, 76.17, w, h, angle, override=None if auto else opacity)
    if poly:
        points = tuple(box.point(i, j) for i,j in poly)
        box = replace(box, inner_vertices=points)
        depth, cov, _ = inner_tone.geometry(points, np.s_[0:SHAPE[0],0:SHAPE[1]])
        a, b = np.array(points[:2])
        axis = (b-a) / np.linalg.norm(b-a)
        y, x = np.indices(SHAPE) + .5
        x -= .5*(a+b)[0]
        y -= .5*(a+b)[1]
        u = x*axis[0]+y*axis[1]
        v = y*axis[0]-x*axis[1]
    else:
        sides, _, cov = engine55.geometry(SHAPE, box.rect())
        v, u = sides[0], sides[3]-w*.5
        depth = np.minimum.reduce(sides)
    return box, u, v, depth, cov


def run(data, scene, opacity, rim):
    box, u, v, depth, cov = data
    truth = np.full(SHAPE, 211., float)
    if scene == 'gradient':
        # Smooth gradient gives 14-20 levels across the two sampling shoulders.
        truth += 30.*np.tanh((v-.5)/12.) + 10.*np.sin(u/19.)
    elif scene == 'gray-step':
        # A 27-level change between the two sides, with no actual stroke.
        truth -= 27.*np.clip((v+.35)/1.05, 0., 1.)
    elif scene == 'dark':
        truth[:] = 88.
    pen = np.zeros(SHAPE)
    if scene == 'cross-ink':
        pen += 148.*np.clip(1.51-abs(u+.45*v+9.), 0., 1.)
        pen += 34.*np.exp(-.5*((u-.30*v-3.)/.74)**2)
    if scene == 'pale-pen':
        # A genuine faint stroke following the top edge, with slight drift.
        pen += 16.*np.clip((21.-abs(u))/3., 0., 1.)*np.exp(-.5*((v-.87-.016*u)/.62)**2)
    truth -= pen
    transfer = 1.-opacity*cov
    if rim:
        transfer -= .032*np.clip((29.-abs(u))/5., 0., 1.)*np.exp(-.5*((v-.84)/.53)**2)
    raw = np.rint(truth*transfer).astype('uint8')
    pic, (r,) = repair.restore(Image.fromarray(raw), [box], algorithm='flat')
    out = np.asarray(pic.convert('L'), float)
    active = (abs(v-.84) <= .62) & (abs(u)<24.)
    edge = active & (pen < 1.)
    ink = (abs(v-.84)<1.58) & (abs(u)<24.) & (pen > 5.)
    other = (abs(depth)<1.8) & ((abs(u)>31.) | (v>3.5))
    err = abs(out-truth)
    return [err[edge].mean(), (truth[edge]-out[edge]>6).mean()*100,
            err[ink].mean() if ink.any() else np.nan,
            err[other].mean(), int(r.get('flat_compact_pixels',0)>0),
            int(r.get('flat_compact_pixels',0))]


def stats(key, rows):
    arr = np.array(rows)
    means = [f'{x[np.isfinite(x)].mean():7.3f}' if np.isfinite(x).any() else '      -' for x in arr.T[:4]]
    counts = [f'{int(x):5}' for x in arr[:,4:].sum(axis=0)]
    print(key.ljust(24), f'{len(arr):3}', *means, *counts, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detail', action='store_true')
    parser.add_argument('--auto', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    t0 = perf_counter()
    print(app_info.VERSION, 'auto' if args.auto else 'known opacity')
    print('Subset                     n  bg-MAE dark>6% ink-MAE   other  hits    px')
    groups = defaultdict(list)
    for shape, (angle, opacity) in product(SHAPES, ANGLES):
        data = make(shape, angle, opacity, args.auto)
        for scene, rim in product(SCENES, (True, False)):
            row = run(data, scene, opacity, rim)
            kind = 'rim' if rim else 'control'
            if args.detail:
                stats(f'{kind} {shape} {scene} {angle}', [row])
            for label in ('all', shape, scene):
                groups[f'{kind} {label}'].append(row)
    for k in sorted(groups, key=lambda key: key.startswith('control')):
        stats(k, groups[k])
    print('seconds', round(perf_counter()-t0,2))
