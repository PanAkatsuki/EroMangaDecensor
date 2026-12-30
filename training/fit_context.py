"""Train both context review heads on exported numeric candidate features.

Each row has 113 local features, its rotated IoU against the nearest final
inner outline, the v2.0 selection tier (0 auto, 1 pending, 2 reserve), and a
page weight. Only use pages permitted for training. Hold out entire books
before building the input. No paths, page IDs or positions enter the model.
"""
from pathlib import Path
import numpy as np
from fit_review import train


def fit(features, overlap, tier, quality, rounds=104):
    n = len(features)
    if (features.shape != (n, 113) or any(v.shape != (n,) for v in (overlap, tier, quality))
            or not all(np.isfinite(v).all() for v in (features, overlap, tier, quality))
            or not np.isin(tier, [0, 1, 2]).all() or np.min(quality, initial=0) < 0):
        raise ValueError("Invalid context training data")
    rng = np.random.default_rng(2719)
    good = overlap >= .54
    bad = overlap < .15
    original = tier == 0
    # Sample diverse background while retaining the high scoring mistakes.
    hard = (features[:, 61] > .09) | (features[:, 0] > .56)
    boundary = (features[:, 73] > .23) & (features[:, 67] < .18)
    sampled = hard | boundary | (rng.random(n) < .095)
    heads = {}
    for name in ("confirm", "recover"):
        if name == "confirm":
            use = (good | bad) & (original | (tier == 1) | (hard & (rng.random(n) < .14)))
            mass = np.where(good, 1.5, 4.8) * np.where(original, 1., .40)
        else:
            use = (good | bad) & (sampled | good | (tier < 2))
            mass = np.where(good, np.where(original, .9, 3.2), np.where(tier < 2, 2.8, 1.))
        y = good[use].astype(float)
        if not y.any() or y.all():
            raise ValueError("Both positive and negative candidates are required")
        x = features[use].copy()
        w = mass[use] * quality[use]
        # Remove absolute brightness as a shortcut. A different publisher may
        # use a different grey level for the entire book.
        x[:, 63:67] = 0
        heads[name] = train(x, y, w, rounds=rounds, depth=4)
    return heads


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with np.load(args.samples, allow_pickle=False) as data:
        model = fit(*(data[name] for name in ("features", "overlap", "tier", "quality")))
    with args.out.open("xb") as file:
        np.savez_compressed(file, **model)
