"""Compare Flat implementations by putting one src directory on PYTHONPATH.

Synthetic numeric fixtures only. Central defects are scored along the affected
span so that a large clean perimeter cannot hide a missed local repair.
"""
import argparse
from itertools import product
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

import algorithms
import app_info
import clean_beta as api
import engine55
import repair


SIZES = ((80, 30), (100, 9))
ANGLES = (0., 34.5)
TONES = (255., 180.)
SCENES = ('full', 'full-ink', 'middle', 'middle-ink', 'clean', 'clean-ink',
          'one-stroke', 'short-stroke')


def measure(size, angle, tone, scene, auto):
    w, h = size
    opacity = .565
    box = api.Region(79.21, 80.68, w, h, angle, override=None if auto else opacity)
    edges, _, coverage = engine55.geometry((160, 160), box.rect())
    depth = np.minimum.reduce(edges)
    u, v = edges[3] - .5*w, edges[0] - .5*h
    center = np.clip((14. - abs(u))/3., 0., 1.)
    truth = np.full_like(depth, tone)
    if scene.endswith('-ink'):
        # Two subpixel strokes cross both long sides within the local region.
        truth -= (tone-35.)*np.clip(1.32-abs(u-.205*v+4.43), 0., 1.)
        truth -= 47.*np.exp(-.5*((u+.23*v-3.56)/.65)**2)
    elif scene.endswith('stroke'):
        # Physical light pen lines on one side with no transfer error.
        strength = center if scene == 'short-stroke' else 1.
        truth -= 21.*np.exp(-.5*((edges[0]-.74)/.48)**2)*strength
    transfer = 1. - opacity*coverage
    middle = scene.startswith('middle')
    if middle or scene.startswith('full'):
        amount = center if middle else 1.
        transfer -= .029*amount*np.exp(-.5*((depth-.77)/.48)**2)
    raw = np.rint(truth*transfer).clip(0, 255).astype('uint8')
    out, (report,) = repair.restore(Image.fromarray(raw), [box], algorithm=algorithms.FLAT)
    out = np.asarray(out.convert('L'), float)
    rim = abs(depth) < 1.75
    active = rim & (center > 0.) if middle else rim
    pen = tone-truth >= 3.
    background = active & ~pen
    ink = active & pen
    err = abs(out-truth)
    changed = int(report.get('flat_compact_pixels', 0))
    return np.array([err[background].mean(), err[ink].mean() if ink.any() else np.nan,
                     100.*(out[background]-truth[background] < -8.).mean(),
                     err[rim & ~active].mean() if middle else np.nan,
                     changed > 0, changed, ((coverage == 0.) & (raw != out)).sum()])


def report(label, cases):
    vals = np.array(cases)
    scores = []
    for col in vals.T[:4]:
        samples = col[np.isfinite(col)]
        scores.append(f'{samples.mean():8.3f}' if samples.size else '       -')
    counts = [f'{int(n):6}' for n in vals[:, 4:].sum(axis=0)]
    print(f'{label:20s} {len(vals):3}', *scores, *counts, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--auto', action='store_true')
    parser.add_argument('--detail', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = perf_counter()
    print(app_info.VERSION, 'auto' if args.auto else 'fixed', flush=True)
    print('group                  N   bg-MAE  pen-MAE  dark>8% rest-MAE   hits pixels outside')
    groups = {}
    for scene, size, angle, tone in product(SCENES, SIZES, ANGLES, TONES):
        result = measure(size, angle, tone, scene, args.auto)
        kind = 'full' if scene.startswith('full') else 'middle' if scene.startswith('middle') else 'control'
        if args.detail:
            report(f'{kind} {size[0]} {angle:g} {tone:g}', [result])
        for key in (scene, f'{size[0]}x{size[1]} {kind}', 'all controls' if kind == 'control' else 'all halos'):
            groups.setdefault(key, []).append(result)
    for label, data in groups.items():
        report(label, data)
    print('Elapsed %.2fs' % (perf_counter()-start))
