"""Account for committed results only. Fit attempts remain separate evidence."""
from contextlib import contextmanager

import numpy as np

import flat_compact
import flat_verdict
import pixel_trace as audit


FIELDS = {'flat_compact': 'flat_contour_sides', 'flat_continuity': 'flat_continuity_sides',
          'flat_guided': 'flat_guided_sides'}


class TileStats(dict):
    def __init__(self):
        super().__init__()
        self.tier_data = []


@contextmanager
def side_details():
    """Reconcile side summaries locally before merging disjoint polygon tiles."""
    trace = audit.active()
    if trace is None:
        yield {}
        return
    saved = {key: trace.facts.pop(key) for key in FIELDS.values() if key in trace.facts}
    try:
        yield trace.facts
    finally:
        for key, rows in saved.items():
            added = trace.facts.get(key)
            trace.facts[key] = rows
            if added is not None:
                flat_compact.merge_sides(trace.facts, added, key)


def _sides(patch, name, mask, stats, details):
    rows = details.get(FIELDS[name], ())
    y, x = np.nonzero(mask)
    ids = flat_compact._coordinates(x, y, patch.contour.vertices)[0]
    counts = np.bincount(ids, minlength=len(patch.contour.vertices))
    used = np.flatnonzero(counts).tolist()
    key = 'flat_compact_accepted' if name == 'flat_compact' else name
    stats[key + '_sides'] = used
    if name == 'flat_compact':
        stats[key] = len(used)
    for row in rows:
        count = int(counts[row['side']])
        if not count and row['pixels']:
            row.update(reason='handled', confidence=None)
        row['pixels'] = count


def record(scene, pool, decision, stats, details):
    patch = scene.patch
    image, winner, offers = decision.image, decision.winner, decision.offers
    chosen = int(np.count_nonzero(winner))
    proposed = int(np.count_nonzero(offers))
    stats.update(flat_candidates_pixels=proposed, flat_chosen_pixels=chosen,
                 flat_competing_pixels=int(np.count_nonzero(offers & (offers - 1))),
                 flat_rejected_pixels=proposed - chosen)
    trace = audit.active()
    for code, name in enumerate(flat_verdict.NAMES[1:], 1):
        if name not in pool.items:
            continue
        mask = winner == code
        count = int(mask.sum())
        stats[name + '_pixels'] = count
        if name in FIELDS:
            _sides(patch, name, mask, stats, details)
        if name in ('flat_seam', 'flat_continuity', 'flat_guided'):
            up = int((image[mask] > patch.base[mask]).sum())
            a, b = ('lightened', 'darkened') if name == 'flat_seam' else ('up', 'down')
            stats[name + '_' + a], stats[name + '_' + b] = up, count - up
        if name == 'flat_continuity':
            counts = np.zeros(3, int)
            for pos, tiers in stats.tier_data:
                counts += np.bincount(tiers[mask[pos]]+1, minlength=3)
            for key, n in zip(('inner', 'dual', 'outer'), counts):
                stats[name + '_' + key] = int(n)
        if name == 'flat_resolve':
            model = pool.items[name]
            stats['flat_resolve_ink'] = int((mask.ravel()[model.index] & model.ink).sum())
        if trace is not None:
            audit.record(name, image, mask)
    if trace is not None:
        audit.record('flat_quality')
        flat_verdict.record(patch, scene.protected, scene.crossing, winner, offers, decision.reason)
