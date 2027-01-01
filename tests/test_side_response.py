"""All physical edges are examined. Only supported residuals are changed."""
from unittest.mock import patch
import numpy as np

import adaptive_screen
import edge_transmission
import engine55
import pixel_trace
import repair
import side_response
from rim_geometry import Contour
from test_transmission import fixture, OPTS


def trace(poly, kind):
    page, r, d, truth = fixture(poly, kind)
    with patch.object(adaptive_screen, 'detect', return_value=None):
        q = pixel_trace.inspect(page, [r], 0, **OPTS)
        result, (m,) = repair.restore(page, [r], **OPTS)
    assert not m['period_px']
    assert np.array_equal(np.asarray(result)[q.region], q.image)
    n = 5 if poly else 4
    assert m['transmission_checked'] == m['side_response_checked'] == n
    records = m['side_response_edges']
    assert [v['index'] for v in records] == list(range(n))
    count = q.count('side_response')
    assert sum(v['pixels'] for v in records) == count == m['side_response_pixels']
    assert m['side_response_up'] + m['side_response_down'] == count
    if kind in ('shadow', 'step', 'clean'):
        assert not count
        return
    changed = set(m['side_response_sides'])
    if poly:
        assert {2, 3} <= changed  # short segments missed by the high-order fit
        assert set(m['transmission_sides']) | changed == set(range(n))
    pre, post = q.pair('side_response')
    mask = (pre != post).any(2)
    depth, target = d[q.region], truth[q.region]
    assert not np.any(mask & ((depth <= -1.65) | (depth >= 2.1) | (target < 40.)))
    if count:
        def error(a):
            return np.mean(abs(a[:,:,0][mask]-target[mask]))
        assert error(post) < error(pre)


def ownership():
    page, r, d, _ = fixture(True)
    raw = np.asarray(page)[:,:,0].astype(float)
    cov = engine55.cdf(d/engine55.SIGMA)
    base = np.minimum(255., raw/(1.-r.override*cov))
    full = np.ones_like(d, bool)
    left = np.indices(raw.shape)[1] < r.x
    def drive(vertices, tiles):
        c = Contour(raw.shape, np.s_[:,:], None, None, vertices, d)
        report = {}
        init = edge_transmission.refine(raw, base, cov, c, r.override, report, full, None)
        c.border_fixed = init != base
        out = init.copy()
        for tile in tiles:
            part = side_response.finish(init, cov, c, tile, report)
            assert np.array_equal(init[~tile], part[~tile])
            out[tile] = part[tile]
        assert report['side_response_checked'] == 5
        assert report['side_response_pixels'] == np.count_nonzero(out != init)
        if any(t.any() for t in tiles):
            assert report['side_response_pixels'] > 0
        else:
            assert all(v['mode'] == 'masked' for v in report['side_response_edges'])
        return out
    one = drive(r.inner_vertices, [full])
    assert np.array_equal(one, drive(r.inner_vertices[::-1], [full]))
    assert np.array_equal(one, drive(r.inner_vertices, [left, ~left]))
    drive(r.inner_vertices, [~full])


if __name__ == '__main__':
    for polygon in (False, True):
        for signal in ('clean', 'shadow', 'step', 'paired', 'stroke'):
            trace(polygon, signal)
    ownership()
