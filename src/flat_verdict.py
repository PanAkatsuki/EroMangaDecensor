"""Flat solver decisions for the selected inspector region only."""
import numpy as np

import pixel_trace


# Winner zero is the original inversion. Only proposals use a bit in offers.
NAMES = ('inverse', 'flat_profile', 'flat_seam', 'flat_review', 'flat_corners',
         'flat_strokes', 'flat_local', 'flat_compact', 'flat_continuity',
         'flat_guided', 'flat_resolve', 'flat_gradient', 'flat_smooth', 'flat_paper',
         'flat_transfer', 'flat_nominal', 'flat_balance')
REASONS = ('无候选方案', '唯一有效方案', '多个方案中择优', '保护线条', '证据不足',
           '受边界限制', '保持原值')
_DTYPE = np.dtype([('offers', '<u2'), ('winner', 'u1'), ('reason', 'u1'), ('flags', 'u1')])
_SEEN, _PROTECTED, _CROSSING = 1, 2, 4


def record(patch, protected, crossing, winner, offers, reason):
    """Copy only the unpadded part of this tile. Ownership is settled at finish."""
    trace = pixel_trace.active()
    if trace is None or not trace.flat or trace.crop is None:
        return
    if trace.flat_verdict is None:
        trace.flat_verdict = np.zeros(trace.shape, _DTYPE)
    source, target = trace.crop
    view = trace.flat_verdict[target]
    view['offers'] = offers[source]
    view['winner'] = winner[source]
    view['reason'] = reason[source]
    # A fixed border may belong to this box but be outside the solver.
    # Keep actual rejected offers so their boundary reason is still visible.
    seen = patch.owned[source] | (view['offers'] != 0)
    view['flags'] = (seen * _SEEN | protected[source] * _PROTECTED
                     | crossing[source] * _CROSSING)


def describe(trace, x, y, word):
    """Use local inspector coordinates and exclude writes won by another box."""
    from ui_locale import tr

    decisions = getattr(trace, 'flat_verdict', None)
    if decisions is None or not trace.owned[y, x]:
        return ()
    row = decisions[y, x]
    flags = int(row['flags'])
    if not flags & _SEEN:
        return ()
    winner, offers, reason = int(row['winner']), int(row['offers']), int(row['reason'])
    source = word(NAMES[winner]) if winner else tr('保留反算结果')
    summary = [tr('本像素采用 {0}', source), tr(REASONS[reason])]
    if flags & _PROTECTED and reason != 3:
        summary.append(tr('保护线条'))
    if flags & _CROSSING:
        summary.append(tr('线条穿过边界'))
    lines = [' · '.join(summary)]
    if offers:
        labels = [word(name) for bit, name in enumerate(NAMES[1:]) if offers & (1 << bit)]
        lines.append(tr('候选方案 {0}', ' · '.join(labels)))
    return tuple(lines)
