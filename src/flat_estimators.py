"""Generate competing Flat estimates from an immutable reconstruction."""
import numpy as np

import flat_compact
import flat_continuity
import flat_corners
import flat_fill
import flat_gradient
import flat_guided
import flat_local
import flat_optics
import flat_profile
import flat_review
import flat_seam
import flat_strokes
import flat_transfer


def edge(scene, pool, stats, field):
    p = scene.patch
    raw, base, cov, d = p.raw, p.base, p.coverage, p.dist
    alpha, contour = p.opacity, p.contour
    open_mask, protected = scene.writable, scene.protected
    if contour is None:
        return

    # Each family starts with the same unmodified inverse. The review
    # measures the error *remaining in its own fit*, not in another model.
    flat_transfer.propose(scene, pool, stats)
    optical = flat_optics.analyze(p, protected, scene.support, stats)
    pool.add('flat_profile', flat_profile.refine(raw, base, cov, d, alpha, contour,
                                                 open_mask, stats))
    short = scene.support if .12 < alpha < .86 else {}
    seam = flat_seam.correct(raw, base, contour, alpha, stats, open_mask, short=short)
    pool.add('flat_seam', seam)
    # Interior noise estimates provide cleaner reference samples for the
    # corner and retry fits. Keep the raw signal available for all inversions.
    support = np.where(seam != base, seam, field)
    retries = {}
    reviewed = flat_review.refine(raw, base, support, alpha, contour, open_mask, stats,
                                  short=short, retries=retries)
    pool.add('flat_review', reviewed, parent=support)
    tips = flat_corners.refine(raw, base, reviewed, d, cov, alpha, contour,
                               open_mask, protected, stats, short=short)
    pool.add('flat_corners', tips, parent=reviewed)
    # Correlated ringing is less certain than a measured physical shift.
    # Let a fit confirmed by a second model spend only the remaining budget.
    resolved = flat_optics.resolve(p, tips, optical, protected, stats)
    pool.add('flat_resolve', resolved, parent=tips, evidence=optical)
    pool.add('flat_strokes', flat_strokes.refine(raw, base, reviewed, alpha, contour,
                                                 p.owned & ~scene.crossing, protected, stats),
             parent=reviewed)
    if retries:
        pool.add('flat_local', flat_local.refine(raw, base, base, alpha, contour,
                                                 open_mask, protected, stats, retries))
    if flat_compact.eligible(contour, alpha):
        compact = flat_compact.refine(p, tips, open_mask, protected, stats)
        pool.add('flat_compact', compact, parent=tips)
    else:
        reason = 'opacity' if not .1 < alpha < .9 else 'short'
        flat_compact.report_sides(contour, {}, reason)
    if not .1 < alpha < .9:
        flat_compact.report_sides(contour, {}, 'opacity', field='flat_guided_sides')
        flat_compact.report_sides(contour, {}, 'opacity', field='flat_continuity_sides')


def interior(scene, pool, stats):
    # Model the low-frequency illumination first. No simulated edge repair
    # can become a donor, create a paper bridge or inflate the noise estimate.
    p = scene.patch
    field = p.base
    if p.contour is not None:
        field = flat_gradient.refine(p.raw, p.base, p.coverage, p.dist, p.opacity, p.contour,
                                     scene.writable, stats)
        pool.add('flat_gradient', field)
    smooth, paper, white = flat_fill.propose(np.asarray(field, dtype='f'), field, p.dist,
                                             scene.reference, scene.writable, scene.noise,
                                             scene.attenuation, stats=stats)
    stats['flat_white'] = None if white is None else round(white, 2)
    pool.add('flat_smooth', smooth, parent=field)
    pool.add('flat_paper', paper, parent=smooth)
    return paper


def complete(scene, pool, stats):
    """Use a provisional consensus as support for holes, never as a second edit."""
    decision = pool.choose()
    p = scene.patch
    if p.contour is None or not .1 < p.opacity < .9:
        return decision
    gaps = scene.writable & (decision.winner == 0)
    predicted = flat_continuity.refine(p, decision.image, gaps, scene.protected, stats)
    pool.add('flat_continuity', predicted, parent=decision.image)
    # The guide and gap fit independently read the same provisional result.
    # Neither one can use a new correction supplied by the other as a donor.
    guided = flat_guided.refine(p, decision.image, scene.protected, stats, crossing=scene.crossing)
    pool.add('flat_guided', guided, parent=decision.image)
    pool.balance()
    return pool.choose()
