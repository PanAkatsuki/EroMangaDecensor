"""Paired Flat stress fixtures. Run with the chosen build's src on PYTHONPATH.

No source images. Perturbed and control runs have identical geometry, art
and noise; the control is measured on the exact same target locations.
Labels 'inner' and 'outer' describe the damaged reference, not the donor.
"""
import argparse
from collections import defaultdict
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from benchmark_bridge import app_info, geometry, repair

CASES = ('inner-grain', 'outer-grain', 'inner-ink', 'outer-ink',
         'both-grain', 'both-ink', 'inner-step', 'outer-step',
         'inner-cross', 'outer-cross', 'inner-pencil', 'outer-pencil')
SETUPS = (('rect', -48.4, .582), ('rect', 6.6, .45), ('notch', 31.7, .655))


def pattern(uv, scene, seed):
    """Return a locally sloped fill with clutter limited to the reference strips."""
    _, u, z, _, _ = uv
    side, style = scene.split('-')
    rng = np.random.default_rng(seed)
    fill = (207., 163., 193.)[seed] + .17*u + .48*z
    pen = np.zeros_like(u)
    active = (abs(u) < 29.) & (abs(z) > 2.05) & (abs(z) < 6.6)
    if side != 'both':
        active &= z > 0 if side == 'inner' else z < 0
    if style == 'ink':
        # Hatched line ends stop just before the boundary band.
        path = abs((u+.65*z+2.7) % 5.4-2.7)
        pen[active] = 142.*np.clip(2.25-path[active], 0., 1.)
    else:
        fill[active] += rng.normal(0., 19., u.shape)[active]
    if style == 'step':
        fill -= 35.*np.clip(z+.026*u+.32, 0., 1.)
    elif style == 'cross':
        pen = 117.*np.clip(1.62-abs(u-.31*z-7.), 0., 1.)
        pen += 31.*np.exp(-.5*((u+.47*z+6.)/.84)**2)
    elif style == 'pencil':
        pen = 16.*np.exp(-.5*((z-.55-.055*u)/.5)**2)
    truth = np.clip(fill-pen, 0., 255.)
    # Broken patches of both polarities on opposite halves of the same side.
    marked = ((abs(u)<23.) & (abs(u)>1.5) & (abs(z-.63)<.69)
              & ((u+26.)%6.2 < 3.1) & (pen<2.))
    residual = marked * np.where(u<0., -5., 5.)
    return truth, pen, residual


def evaluate(uv, data, opacity, on):
    box, u, z, _, cov = uv
    truth, pen, residual = data
    raw = truth*(1.-opacity*cov)+on*residual
    image = Image.fromarray(np.clip(np.rint(raw), 0, 255).astype('uint8'))
    result, (report,) = repair.restore(image, [box], algorithm='flat')
    err = abs(np.asarray(result.convert('L'), float)-truth)
    band = (abs(u)<23.) & (abs(z)<1.99)
    stroke = (abs(u)<23.) & (abs(z)<5.8) & (pen>4.)
    marks = residual != 0.
    clean = band & ~marks & (pen<2.)
    def score(mask):
        return err[mask].mean() if mask.any() else np.nan
    writes = tuple(report.get('flat_continuity_'+k, 0)
                   for k in ('pixels','outer','inner','dual'))
    return (score(marks), score(residual<0.), score(residual>0.),
            score(stroke), score(clean), *writes)


def summarize(name, results):
    matrix = np.asarray(results, float)
    mean = [f'{np.nanmean(col):7.3f}' if np.isfinite(col).any() else '      -'
            for col in matrix.T[:5]]
    counts = [f'{n:5.0f}' for n in matrix[:,5:].sum(0)]
    print(f'{name:30s} {len(results):2d}', *mean, *counts, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--auto', action='store_true', help='estimate opacity')
    cli.add_argument('--detail', action='store_true', help='per-fixture output')
    args = cli.parse_args()
    cv2.setNumThreads(1)
    begin = perf_counter()
    print(app_info.VERSION, 'auto' if args.auto else 'fixed', flush=True)
    print('Scene (contaminated side)       N  target    dark  bright  stroke   clean   all   out    in  dual')
    groups = defaultdict(list)
    for seed, (kind, tilt, opacity) in enumerate(SETUPS):
        uv = geometry(kind, tilt, opacity, args.auto)
        for case in CASES:
            data = pattern(uv, case, seed)
            side, style = case.split('-')
            category = side+'-weak' if style in ('grain','ink') else style
            for on, label in ((True,'defect'), (False,'clean')):
                result = evaluate(uv, data, opacity, on)
                if args.detail:
                    summarize(f'{label} {case} {kind} {tilt}', [result])
                for key in ('all', category):
                    groups[label+' '+key].append(result)
                if category in ('inner-weak','outer-weak'):
                    groups[label+' one-weak'].append(result)
    for name, results in sorted(groups.items()):
        summarize(name, results)
    print('seconds', round(perf_counter()-begin, 2))


if __name__ == '__main__':
    main()
