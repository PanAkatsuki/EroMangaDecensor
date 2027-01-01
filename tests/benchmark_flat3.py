"""Known-image Flat benchmark, with a deterministic synthetic line crossing each box.

Use the same script with either build's src directory. Values are averages of
per-case absolute errors in 8-bit gray. There is no clean interior for 7 px.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--src', type=Path, default=Path(__file__).resolve().parents[1] / 'src')
args = parser.parse_args()
sys.path.insert(0, str(args.src.resolve()))

import algorithms
import clean_beta as api
import engine55
import repair


def case(angle, mode, offset, noise, manual, short, alpha):
    y, x = np.indices((148, 184), dtype=float)
    box = api.Region(92.3, 72.8, 111., short, angle, override=alpha)
    sides, _, coverage = engine55.geometry(x.shape, box.rect())
    distance = np.minimum.reduce(sides)
    truth = {'flat': np.full_like(x, 199.), 'fade': 155. + .19 * x + .1 * y,
             'mixed': np.where(x + y * .34 < 118., 220., 148.)}[mode]
    ink = abs(x - .23 * y - 78.) < .79
    truth[ink] -= 40.
    raw = truth * (1. - alpha * coverage)
    raw += noise * np.random.default_rng(53).normal(size=x.shape) * coverage
    im = Image.fromarray(np.rint(raw.clip(0, 255)).astype('uint8'))
    r = np.deg2rad(angle)
    mark = replace(box, x=box.x - np.sin(r) * offset, y=box.y + np.cos(r) * offset,
                   override=alpha if manual else None)
    result, _ = repair.restore(im, [mark], algorithm=algorithms.FLAT)
    error = abs(np.asarray(result.convert('L'), float) - truth)
    edge = abs(distance) < 1.75
    core = (distance > 4.) & ~ink
    return [error[core].mean() if core.any() else np.nan,
            error[edge & ~ink].mean(), error[edge & ink].mean(),
            100. * (error[edge & ~ink] > 10.).mean()]


def group(noise, offset, manual, width, alpha):
    samples = [case(angle, mode, offset, noise, manual, width, alpha)
               for angle in (0., 16., 37., 68.) for mode in ('flat', 'fade', 'mixed')]
    metrics = ['n/a' if np.isnan(x) else f'{x:.4f}' for x in np.mean(samples, axis=0)]
    print(noise, offset, 'manual' if manual else 'auto', width, alpha, *metrics, flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    print('noise offset mode width opacity core edge crossing above10%')
    for params in [(0., 0.), (0., .3), (0., .5), (2., 0.), (2., .3)]:
        group(*params, True, 36, .55)
    for width in (7, 14, 36):
        for params in [(0., 0.), (1., -.42)]:
            group(*params, False, width, .59)
