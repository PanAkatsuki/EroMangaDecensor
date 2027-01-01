"""Flat edge continuity probe. Supply the build's src on PYTHONPATH.

All inputs are generated in memory, in original pixel coordinates.
For each localized perturbation a matched control retains identical art,
subpixel geometry, quantization and opacity. No user files are accessed.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

import app_info
import engine55
import inner_tone
import repair
from clean_beta import Region


SIZE = (124, 130)
SHAPES = {'rect': (77., 21.), 'thin': (80., 5.75), 'notch': (85., 29.)}
CASES = ('point', 'broken', 'weak-dark', 'bright', 'two-way', 'pale-line',
         'hard-step', 'crossing')
SETTINGS = ((0., .48), (41., .666))


def geometry(kind, angle, opacity, auto):
    w, h = SHAPES[kind]
    box = Region(65.27, 61.79, w, h, angle, override=None if auto else opacity)
    if kind == 'notch':
        pts = tuple(box.point(a, b) for a, b in (
            (-.9, -.63), (.84, -.94), (.98, .26), (.64, .19),
            (.72, .97), (-.93, .94)))
        box = replace(box, inner_vertices=pts)
        d, cov, _ = inner_tone.geometry(pts, np.s_[0:SIZE[0], 0:SIZE[1]])
        a, b = np.asarray(pts[:2])
        tx, ty = (b-a)/np.linalg.norm(b-a)
        y, x = np.indices(SIZE) + .5
        x -= (a[0]+b[0])*.5
        y -= (a[1]+b[1])*.5
        u, z = x*tx+y*ty, y*tx-x*ty
    else:
        sides, _, cov = engine55.geometry(SIZE, box.rect())
        d = np.minimum.reduce(sides)
        u, z = sides[3] - .5*w, sides[0]
    return box, u, z, d, cov


def fixture(uv, case):
    """Prepare a clean source and localized signed change in observed levels."""
    _, u, z, _, _ = uv
    truth = np.full(SIZE, 194.)
    pen = np.zeros_like(u)
    error = np.zeros_like(u)
    band = (abs(u) < 22.) & (abs(z-.74) <= .58)
    if case == 'point':
        error.flat[np.argmin((u-4.4)**2 + (z-.87)**2)] = -8.
    elif case == 'broken':
        truth[:] = 228.
        error[band & (np.mod(u+30., 6.3) < 2.15)] = -5.5
    elif case == 'weak-dark':
        truth = 129. + .19*u + 13.*np.tanh((z-.4)/7.)
        error[band] = -2.5
    elif case == 'bright':
        truth = 169.+.29*u-.71*z
        error[band & (u > -8.) & (u < 11.)] = 7.
    elif case == 'two-way':
        truth = 118.+.21*u+8.*np.sin((u+z)*.12)
        error[band & (u < -6.)] = -5.
        error[band & (u > 6.)] = 5.
    elif case == 'pale-line':
        # Faint original line, nearly parallel to the marked boundary.
        pen = 16.*np.exp(-.5*((z-.9-.014*u)/.50)**2)
        error[band & (np.mod(u, 9.) < 2.)] = -4.
    elif case == 'hard-step':
        # A real transition intersecting the repair band at a shallow angle.
        truth -= 39.*np.clip(z-.04*u+.1, 0., 1.)
        error[band & (np.mod(u, 7.) < 2.8)] = 5.
    else:
        pen = 136.*np.clip(1.5-abs(u+.72*z+6.), 0., 1.)
        pen += 32.*np.exp(-.5*((u-.24*z-5.)/.63)**2)
        error[band] = -4.
    return truth-pen, pen, error


def measure(uv, source, opacity, perturb):
    box, u, z, d, cov = uv
    truth, pen, error = source
    raw = truth*(1.-opacity*cov) + (error if perturb else 0.)
    image = Image.fromarray(np.rint(raw).clip(0, 255).astype('uint8'))
    restored, (report,) = repair.restore(image, [box], algorithm='flat')
    result = np.asarray(restored.convert('L'), float)
    diff = result-truth
    target = error != 0.
    ink = (pen > 4.) & (abs(u) < 24.) & (abs(z) < 2.1)
    rest = (abs(d) < 1.9) & ~target & ~ink
    return (np.mean(abs(diff[target])), np.mean(abs(diff[target]) > 4.)*100.,
            np.mean(abs(diff[ink])) if ink.any() else np.nan,
            np.mean(abs(diff[rest])), int(report.get('flat_continuity_pixels', 0) > 0),
            report.get('flat_continuity_up', 0), report.get('flat_continuity_down', 0))


def summarize(label, values):
    rows = np.asarray(values, float)
    means = [f'{np.nanmean(col):7.3f}' if np.isfinite(col).any() else '      -'
             for col in rows.T[:4]]
    totals = [f'{int(v):5}' for v in rows[:, 4:].sum(axis=0)]
    print(f'{label:27} {len(rows):3}', *means, *totals, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--auto', action='store_true', help='Estimate opacity')
    parser.add_argument('--detail', action='store_true', help='List every fixture')
    args = parser.parse_args()
    start = perf_counter()
    cv2.setNumThreads(1)
    print(app_info.VERSION, 'auto' if args.auto else 'known opacity')
    print('Subset                        N    MAE   err>4%  inkMAE  restMAE   hit    up  down')
    groups = defaultdict(list)
    for shape in SHAPES:
        for angle, opacity in SETTINGS:
            uv = geometry(shape, angle, opacity, args.auto)
            for case in CASES:
                source = fixture(uv, case)
                for active in (True, False):
                    col = 'defect' if active else 'control'
                    value = measure(uv, source, opacity, active)
                    if args.detail:
                        summarize(f'{col} {shape} {case} {angle:g}', [value])
                    for subset in ('all', shape, case):
                        groups[f'{col} {subset}'].append(value)
    for col in ('defect', 'control'):
        for key in ('all', *SHAPES, *CASES):
            summarize(f'{col} {key}', groups[f'{col} {key}'])
    print('seconds', round(perf_counter()-start, 2))
