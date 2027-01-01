"""One decision per pixel. Estimators submit absolute values, never additive edits."""
from dataclasses import dataclass

import numpy as np

from flat_analysis import shoulders, corroborate
from flat_verdict import NAMES


# Confidence before consulting independent shoulders. A fitted transfer can
# outrank a good interpolation. A one-sided rescue needs stronger agreement.
TRUST = {
    'flat_profile': .83, 'flat_seam': .70, 'flat_review': .82,
    'flat_corners': .89, 'flat_strokes': .72, 'flat_local': .69,
    'flat_compact': .85, 'flat_continuity': .48, 'flat_guided': .92,
    'flat_resolve': .91, 'flat_gradient': .38, 'flat_smooth': .42, 'flat_paper': .52,
    'flat_transfer': .95, 'flat_nominal': 1., 'flat_balance': .90,
}


@dataclass(frozen=True)
class Offer:
    name: str
    index: np.ndarray
    value: np.ndarray
    trust: np.ndarray
    ink: np.ndarray


@dataclass(frozen=True)
class Decision:
    image: np.ndarray
    winner: np.ndarray
    offers: np.ndarray
    reason: np.ndarray


class Candidates:
    """Sparse alternatives. Snapshots can support other fits but never claim pixels."""

    def __init__(self, scene):
        self.scene = scene
        self.base = scene.patch.base
        self.items = {}
        self.preserve = np.zeros(self.base.shape, bool)

    def add(self, name, proposed, *, parent=None, evidence=(), preserve=None):
        if preserve is not None:
            self.preserve |= preserve
        if name in self.items:
            raise ValueError('Duplicate Flat estimator: ' + name)
        # A coupled model (e.g. noise on a gradient) owns just its new
        # estimates, not the values it reads from its conditioning field.
        before = self.base if parent is None else parent
        if proposed is before:
            index = np.empty(0, dtype=np.intp)
        else:
            rounded = np.rint(proposed)
            changed = rounded != np.rint(before)
            if before is not self.base:
                changed &= rounded != np.rint(self.base)
            index = np.flatnonzero(changed)
        value = proposed.ravel()[index]
        trust = np.full(len(index), TRUST[name], dtype='f')
        ink = np.zeros(len(index), bool)
        if name == 'flat_nominal':
            ink[:] = self.scene.protected.ravel()[index]
        if len(index) and evidence:
            # Only a verified physical fit may re-invert a crossing.
            for model in evidence:
                pixel = np.ravel_multi_index(model.pos, self.base.shape)
                ids = np.searchsorted(index, pixel).clip(max=len(index)-1)
                live = index[ids] == pixel
                take = ids[live]
                conf = model.confidence[live]
                dark = abs(np.clip(model.estimate[live], 0., 255.) - model.reference[live])
                line = self.scene.protected.ravel()[pixel[live]] | (dark > np.maximum(11., 3.*model.noise[live]))
                ink[take] = line & model.stroke[live] & (conf > .82)
                trust[take] = np.where(model.optical[live], .79, .70) + .19 * conf
        self.items[name] = Offer(name, index, value, trust, ink)

    def balance(self):
        """Estimate a bounded residual only where independent methods agree.

        Two models from the same seam fit count as one vote. The estimate
        is also absolute and competes under the same rules as every other
        proposal. Disagreement, shadows and line guards keep the original
        alternatives in control.
        """
        if self.scene.patch.contour is None:
            return
        families = (('flat_seam', 'flat_review', 'flat_local'), ('flat_corners',),
                    ('flat_profile', 'flat_resolve'), ('flat_compact',), ('flat_guided',))
        vote = np.zeros(self.base.shape, 'i1')
        limit = np.zeros(self.base.shape, 'f')
        strongest = np.zeros_like(limit)
        for names in families:
            strongest.fill(0.)
            for name in names:
                item = self.items.get(name)
                if item is None:
                    continue
                ix = item.index
                move = item.value - self.base.ravel()[ix]
                better = np.abs(move) > np.abs(strongest.flat[ix])
                strongest.flat[ix[better]] = move[better]
            vote += np.sign(strongest).astype('i1')
            np.maximum(limit, np.abs(strongest), out=limit)
        p = self.scene.patch
        index = np.flatnonzero(self.scene.writable & ~self.preserve & (abs(vote) >= 2)
                               & (limit >= 3.) & (abs(p.dist) < 2.15))
        if not len(index):
            return
        target, noise, confidence = np.zeros((3, len(index)), 'f')
        corroborate(self.scene, index, np.ones(len(index), bool), target, noise, confidence)
        base = self.base.ravel()[index]
        budget = limit.ravel()[index]
        delta = target - base
        agree = np.sign(delta) == np.sign(vote.ravel()[index])
        agree &= (confidence == 1.) & (noise < 2.6) & (base > 110.)
        # No donation from an unrelated paper level or a clipped outline.
        agree &= (abs(delta) <= budget*1.45 + 3.) & (abs(delta) > 2.)
        if not agree.any():
            return
        shift = delta * np.clip(1. - .035*noise, .87, 1.)
        cap = np.minimum(budget + 10., 55.)
        corrected = self.base.copy()
        corrected.flat[index[agree]] = (base + np.clip(shift, -cap, cap))[agree]
        self.add('flat_balance', corrected)

    def choose(self):
        scene, base = self.scene, self.base
        patch = scene.patch
        winner = np.zeros(base.shape, np.uint8)
        offers = np.zeros(base.shape, np.uint16)
        reason = np.zeros(base.shape, np.uint8)
        for name, item in self.items.items():
            offers.flat[item.index] |= 1 << (NAMES.index(name)-1)
        indices = np.flatnonzero(offers)
        if not len(indices):
            return Decision(base, winner, offers, reason)

        # Restrict the independent background test to the transition.
        band = np.abs(patch.dist.ravel()[indices]) < 2.35
        target, scatter, confidence = np.zeros((3, len(indices)), dtype='f')
        if band.any() and patch.contour is not None:
            target[band], scatter[band], confidence[band] = shoulders(scene, indices[band])
            shared = band & ((offers.ravel()[indices] & (offers.ravel()[indices]-1)) != 0)
            if shared.any():
                corroborate(scene, indices, shared, target, scatter, confidence)
        best = np.full(len(indices), -np.inf, 'f')
        result = base.copy()
        # Stable tie break by estimator ID, independent of insertion order.
        for name in NAMES[1:]:
            item = self.items.get(name)
            if item is None or not len(item.index):
                continue
            idx = item.index
            ids = np.searchsorted(indices, idx)
            owned = patch.owned.ravel()[idx]
            guarded = scene.crossing.ravel()[idx].copy()
            if name not in ('flat_strokes', 'flat_guided'):
                guarded |= scene.protected.ravel()[idx]
            guarded &= ~item.ink
            original = base.ravel()[idx]
            value = np.clip(item.value, 0., 255.)
            target_here = target[ids]
            reliability = confidence[ids] * (~scene.protected.ravel()[idx])
            noise = 1. + scatter[ids]
            gain = np.abs(original - target_here) - np.abs(value - target_here)
            # Use a common error scale even if methods disagree on amplitude.
            # Raw ink contrast takes precedence over a nearby smooth plane.
            error = np.abs(value - target_here)
            affinity = 1. / (1. + error / noise)
            score = item.trust + reliability * (.86 * affinity + .23 * np.clip(gain / 18., -1., 1.))
            unsupported = (reliability > .72) & (gain < -np.maximum(1.8, 1.3 * noise)) & ~item.ink
            if name == 'flat_compact':
                # Dark antialiasing adjacent to a line needs a second
                # witness before a large lift can displace the pen.
                only = offers.flat[idx] == (1 << (NAMES.index(name)-1))
                unsupported |= only & (original < 135.) & (value-original > 8.) & (reliability < .7)
            if name == 'flat_nominal':
                unsupported[:] = False
            else:
                unsupported |= self.preserve.ravel()[idx]
            invalid = ~np.isfinite(item.value) | ~np.isfinite(original)
            equal = np.rint(value) == np.rint(original)
            accept = owned & ~guarded & ~invalid & ~unsupported & ~equal
            reason.flat[idx[~accept]] = 4
            reason.flat[idx[equal]] = 6
            reason.flat[idx[guarded]] = 3
            reason.flat[idx[~owned]] = 5
            take = accept & (score > best[ids])
            best[ids[take]] = score[take]
            winner.flat[idx[take]] = NAMES.index(name)
            result.flat[idx[take]] = value[take]

        selected = winner != 0
        competing = (offers & (offers - 1)) != 0
        reason[selected] = 1
        reason[selected & competing] = 2
        return Decision(result if selected.any() else base, winner, offers, reason)
