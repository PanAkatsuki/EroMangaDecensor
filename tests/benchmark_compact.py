"""Deterministic compact Flat evaluation. Put the selected build’s src directory on PYTHONPATH.

The fixed-opacity default isolates edge reconstruction. --auto also exercises
exposure. MAEs and tail rates are unweighted means of per-case measurements.
Input pages are synthetic, created in memory and discarded.
"""
import argparse
import itertools
import time

import cv2
import numpy as np
from PIL import Image

import algorithms
import app_info
import clean_beta as api
import engine55
import repair


SIZES = [(18., 15.), (12., 10.)]
ANGLES = [0., 31., 69.188]
PAPERS = [255., 182.]
CASES = ('clean', 'pen', 'parallel', 'dark', 'dark-pen', 'echo', 'echo-pen')


def fixture(size, angle, paper, case, auto):
    alpha = .578
    w, h = size
    box = api.Region(48.608, 50.149, w, h, angle, override=None if auto else alpha)
    sides, _, mask = engine55.geometry((99, 96), box.rect())
    dist = np.minimum.reduce(sides)
    u, v = sides[3] - w / 2., sides[0] - h / 2.
    truth = np.full(mask.shape, paper, dtype=float)
    if case.endswith('pen'):
        # Two oblique crossing strokes, antialiased and of different weights.
        truth -= (paper - 35.) * np.clip(1.4 - abs(u + .44*v - 1.55), 0., 1.)
        truth -= 44. * np.clip(1.17 - abs(u + .44*v + 2.55), 0., 1.)
    if case == 'parallel':
        # A genuine single parallel pale stroke at the same depth as a halo.
        truth -= 32. * np.exp(-.5*((sides[0] - .7) / .51)**2)
    transfer = 1. - alpha * mask
    if case.startswith('dark'):
        transfer -= .026 * np.exp(-.5*((dist - .7) / .51)**2)
    if case.startswith('echo'):
        # Outer lobe clips on paper. The inner lobe remains measurable.
        transfer += .055 * np.exp(-.5*((dist + 1.07) / .38)**2)
        transfer -= .036 * np.exp(-.5*((dist - .79) / .48)**2)
    raw = np.rint(truth * transfer).clip(0., 255.).astype('uint8')
    rim = abs(dist) < 1.68
    corner = (np.minimum(sides[0], sides[2]) < 1.68) & (np.minimum(sides[1], sides[3]) < 1.68)
    ink = paper - truth >= 3.
    return box, raw, truth, rim, corner, ink, dist, alpha, mask


def sample(size, angle, paper, case, auto):
    box, raw, truth, rim, corner, ink, dist, alpha, mask = fixture(size, angle, paper, case, auto)
    result, (r,) = repair.restore(Image.fromarray(raw), [box], algorithm=algorithms.FLAT)
    out = np.asarray(result.convert('L'), dtype=float)
    diff = out - truth
    err = abs(diff)
    bg, crossing = rim & ~ink, rim & ink
    def avg(v, m):
        return float(np.mean(v[m])) if m.any() else np.nan
    return [
        avg(err, bg), avg(err, bg & corner), avg((diff < -8.) * 100., bg),
        avg(err, crossing), avg((diff > 6.) * 100., crossing),
        avg(err, (dist > 2.5) & ~ink), 100. * abs(alpha - r['opacity_used']),
        float(np.count_nonzero((out != raw) & (mask == 0.))),
        float(r.get('flat_compact_pixels', 0)), float(r.get('flat_compact_pixels', 0) > 0),
    ]


def show(label, rows):
    vals = np.asarray(rows)
    def fmt(col):
        col = col[np.isfinite(col)]
        return ('%8.3f' % col.mean()) if col.size else '       -'
    print(f'{label:17s} {len(rows):3d}', *(fmt(c) for c in vals.T[:-1]),
          '%4d' % vals[:, -1].sum(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--auto', action='store_true', help='Use automatic opacity instead of .578')
    parser.add_argument('--detail', action='store_true', help='Include every individual case')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = time.perf_counter()
    print(app_info.VERSION, 'auto' if args.auto else 'manual')
    print('case                n  rim-MAE  cor-MAE  dark>8%  ink-MAE  lift>6%  coreMAE  alphaPP  outside  changed  hit')
    extended = {}
    for case in CASES:
        rows = []
        for s, a, p in itertools.product(SIZES, ANGLES, PAPERS):
            row = sample(s, a, p, case, args.auto)
            if args.detail:
                show(f'{s[0]:.0f}x{s[1]:.0f} {a:.2f} {p:.0f}', [row])
            rows.append(row)
            if case.startswith(('dark', 'echo')):
                for tag in (f'size {s[0]:.0f}x{s[1]:.0f}', f'angle {a:g}', f'paper {p:g}', 'all halos'):
                    extended.setdefault(tag, []).append(row)
        show(case, rows)
    print('Halo cases only')
    for label, rows in extended.items():
        show(label, rows)
    print('Elapsed %.2fs' % (time.perf_counter() - start))
