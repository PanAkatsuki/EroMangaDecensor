"""Adaptive fit limits on high-variance Flat window samples."""
import numpy as np

import engine55
import flat_single


def measure(case, seed=6):
    u, v = np.meshgrid(np.arange(-7., 8.), np.arange(-5.25, 5.3))
    t, d = u.T.ravel(), v.T.ravel()
    cov = engine55.cdf(np.clip(d/engine55.SIGMA, -5., 5.))
    alpha = .582
    trans = 1.-alpha*cov
    free = np.ones_like(t, bool)
    clean = 187.+.35*t+.7*d
    anchor = (d < -2.1) | (d > 2.3)
    scatter = np.random.default_rng(seed).normal(0., 6.5, len(d))
    clean += np.where(anchor, scatter, 0.)
    if case == 'sparse':
        free &= (d <= 2.3) | ((abs(t) <= 2.) & (d < 3.))
    if case == 'step':
        clean += np.where(d >= 0., 27., 0.)
    if case == 'noise':
        clean += 4.*np.where(anchor, scatter, 0.)
    raw = clean*trans
    if case in ('pen', 'paired', 'step', 'noise', 'sparse'):
        raw[(d > .34) & (d < 1.41)] -= 12.
    if case not in ('pen', 'blank'):
        raw[(d > -1.36) & (d < -.06)] += 9.
    stats = dict(flat_fit_checked=0, flat_fit_relaxed=0, flat_fit_accepted=0)
    _, proposal = flat_single._measure(t, d, raw/trans, raw, cov, alpha, free, stats)
    return d, proposal, stats


def run():
    for seed in range(2, 10):
        d, pair, counts = measure('paired', seed)
        assert counts == dict(flat_fit_checked=1, flat_fit_relaxed=1, flat_fit_accepted=1)
        active, lift, confidence = pair
        assert active.sum() == 15 and np.all((d[active] > .34) & (d[active] < 1.41))
        assert np.all((lift[active] > 0.) & (lift[active] < 22.))
        assert 0 < confidence < .84
        for case in ('blank', 'pen', 'step', 'sparse', 'noise'):
            _, proposal, stats = measure(case, seed)
            assert proposal is None and stats['flat_fit_accepted'] == 0, (case, seed)
            if case in ('sparse', 'noise'):
                assert stats['flat_fit_relaxed'] == 0
    print('Adaptive uncertainty, paired lobes, sparse and noisy shoulders, steps and pens passed')


if __name__ == '__main__':
    run()
