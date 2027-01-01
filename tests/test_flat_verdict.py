"""Synthetic Flat decisions, including padded tiles and later box ownership."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import flat_verdict
import halftone_steps as steps
import pixel_trace
import ui_locale
import v2_steps


def sample():
    t = pixel_trace.Audit(0)
    t.configure('flat')
    t.region = np.s_[2:3, 1:11]
    t.shape = (1, 10)
    t.original = np.full((4, 12, 3), 70, 'uint8')[t.region]
    t.gray = t.original[..., 0]
    t.tone = t.gray.copy()
    t.prior = np.zeros(t.shape, 'f')
    t.written = np.full(t.shape, .5, 'f')
    weights = np.full((4, 12), .5, 'f')
    weights[2, 8] = .9
    t.report = dict(opacity_used=.55, flat_candidates_pixels=7,
                    flat_competing_pixels=1, flat_chosen_pixels=3, flat_rejected_pixels=4,
                    flat_strokes_hard=2, flat_transfer_pixels=0, flat_nominal_pixels=0,
                    flat_balance_pixels=1)
    shape = (3, 12)
    tile = SimpleNamespace(base=np.full(shape, 70, 'f'), owned=np.ones(shape, bool))
    protected, crossing = np.zeros((2, *shape), bool)
    protected[1, 5] = crossing[1, 5] = True
    winner, reason = np.zeros((2, *shape), 'uint8')
    offers = np.zeros(shape, 'uint16')
    reason[1, 2:10] = [0, 1, 2, 3, 4, 5, 6, 1]
    tile.owned[1, [7, 10]] = False
    high = flat_verdict.NAMES.index('flat_balance')
    assert high == 16
    winner[1, [3, 4, 9]] = [1, high, 1]
    offers[1, 3:10] = 1
    offers[1, 4] |= (1 << (high - 1)) | (1 << (flat_verdict.NAMES.index('flat_nominal') - 1))

    def record():
        flat_verdict.record(tile, protected, crossing, winner, offers, reason)

    token = pixel_trace.current.set(t)
    try:
        record()
        assert t.flat_verdict is None
        t.tracking = True
        t.map_patch(np.s_[0:1, 0:1], np.s_[:, :])
        record()
        assert t.flat_verdict is None
        t.map_patch(np.s_[2:3, 0:10], np.s_[1:2, 1:11])
        # An interleaved pair of opposite changes must cancel in the edge group.
        t.record('flat_lines')
        t.record('flat_optics')
        t.record('flat_transfer', tile.base)
        t.record('flat_nominal', tile.base)
        t.record('flat_local', tile.base + 1)
        t.record('flat_resolve', tile.base)
        t.record('flat_balance', tile.base)
        t.record('flat_quality')
        record()
        reason[:] = 0  # Storage must be independent of solver buffers.
    finally:
        pixel_trace.current.reset(token)
    t.finish(np.full((4, 12, 3), 70, 'uint8'), weights)
    return t


def check(t):
    def lines(x):
        return flat_verdict.describe(t, x, 0, steps.word)

    tr = ui_locale.tr
    assert steps.status(t, 'flat_quality') == 'analysis'
    assert steps.status(t, 'flat_analysis') == 'analysis'
    assert steps.word('net_zero') in steps.details(t, 'rim')[2]
    for key in (*t.groups, 'flat_quality', 'flat_transfer', 'flat_nominal', 'flat_balance'):
        assert v2_steps.title(t, key, steps.word)
        assert all(steps.details(t, key)), key
    assert tr('合成前有候选 {0} px · 多个候选 {1} px · 采纳 {2} px · 保留反算 {3} px',
              7, 1, 3, 4) in steps.details(t, 'flat_quality')[2]
    assert len(lines(0)) == 1
    for x, label in enumerate(flat_verdict.REASONS):
        assert tr(label) in lines(x)[0]
    assert steps.word('flat_profile') in lines(1)[0]
    assert t.owner['flat_balance'] == 'rim'
    assert steps.word('flat_balance') in lines(2)[0]
    assert all(steps.word(name) in lines(2)[1] for name in ('flat_profile', 'flat_nominal', 'flat_balance'))
    for name in ('flat_transfer', 'flat_nominal', 'flat_balance'):
        assert tr('合成前采纳 {0} px', t.report[name+'_pixels']) in steps.details(t, name)[2]
    assert tr('线条穿过边界') in lines(3)[0]
    assert tr('保留反算结果') in lines(4)[0]
    assert t.replaced[0, 7] and not lines(7)
    assert not t.flat_verdict['flags'][0, 7:].any()
    assert not lines(8) and not lines(9)
    assert steps.word('flat_tip')


def integrated():
    from PIL import Image
    from test_flat_bridge import fixture

    box, z, t, coverage, _, _ = fixture()
    raw = 182. * (1. - box.override * coverage)
    for x, offset in ((-16., -6.), (14., 6.)):
        raw.flat[np.argmin((z - .74)**2 + (t - x)**2)] += offset
    im = Image.fromarray(np.rint(raw).astype('uint8'))
    trace = pixel_trace.inspect(im, [box], 0, algorithm='flat')
    assert set(trace.history) <= set(trace.owner)
    assert trace.flat_verdict is not None
    winners = trace.flat_verdict['winner']
    offers = trace.flat_verdict['offers']
    assert np.count_nonzero(winners) == trace.report['flat_chosen_pixels'] > 0
    for code, name in enumerate(flat_verdict.NAMES[1:], 1):
        chosen = winners == code
        assert np.count_nonzero(chosen) == trace.count(name)
        assert np.all(offers[chosen] & (1 << (code - 1)))
        if chosen.any():
            assert np.array_equal(np.flatnonzero(chosen), trace.layers[name].indices)


if __name__ == '__main__':
    integrated()
    trace = sample()
    for language in ('zh', 'en', 'ja'):
        with patch.object(ui_locale, 'LANG', language):
            check(trace)
    print('Flat verdict selection, clipping, ownership, grouping and three languages OK')
