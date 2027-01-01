"""Independent optical evidence for Flat edges.

Estimate transfer on the unmodified raster. A model may explain the transition
but does not own a pixel. It competes with other estimates in the Flat
decision stage. Ink is never a fill target.
"""
from dataclasses import dataclass

import numpy as np
from engine55 import SIGMA, cdf, unit
import flat_seam
import pixel_trace as audit


@dataclass
class Evidence:
    pos: tuple
    estimate: np.ndarray
    reference: np.ndarray
    noise: np.ndarray
    confidence: np.ndarray
    optical: np.ndarray
    stroke: np.ndarray


def _transition(d, shift, width, opacity):
    return 1. - opacity * cdf(np.clip((d - shift) / width, -6., 6.))


def _smooth(d, t, raw, base, pred, noise, alpha, valid):
    """Fit the two parameters of a monotone physical transition.

    The initial inverse can saturate, so neither parameter is inferred from
    its brightness. Both halves of the run must benefit independently.
    """
    use = valid & (abs(d) < 2.) & (pred > 68.) & (pred < 270.)
    if use.sum() < 18:
        return
    nominal = _transition(d, 0., SIGMA, alpha)
    contrast = raw - pred*nominal
    centre = use & (abs(d) < 1.22)
    if centre.sum() < 10 or np.median(abs(contrast[centre])) < max(.92, .80*noise):
        return
    # A line parallel to a seam also has a sharp peak. Do not let a
    # single dark row shift the contour or determine the blur width.
    shift, width = fit_transition(d[use], pred[use], raw[use], alpha, noise)
    if abs(shift) > .87 or (abs(shift) < .04 and abs(width-SIGMA) < .045):
        return
    transfer = _transition(d, shift, width, alpha)
    error = raw - pred*transfer
    new = np.minimum(255., raw/transfer)
    target = np.minimum(pred, 255.)
    before = abs(base-target)
    after = abs(new-target)
    gain = np.minimum(before, 42.) - np.minimum(after, 42.)
    # Reject ringing beyond the plateau, rather than explaining it by an
    # unrealistically sharp edge. Accept the middle only with two flanks.
    overshoot = use & (d < -.64)
    undershoot = use & (d > .64)
    if (overshoot.sum() > 3 and undershoot.sum() > 3 and
            np.median(error[overshoot]) > max(1.1, .90*noise) and
            np.median(error[undershoot]) < -max(1.1, .90*noise)):
        return
    # Coarse rasterization may leave only two central rows. An apparent
    # sharp transition cannot explain values beyond the physical plateaus.
    for sign, plateau in ((-1., 1.), (1., 1.-alpha)):
        shoulder = use & (sign*d>.85)
        if (shoulder.sum()>=5 and
                np.median(sign*(pred[shoulder]*plateau-raw[shoulder]))>max(1.6,1.2*noise)):
            return
    reliable = use & (abs(error) <= max(3.5, 2.35*noise))
    spread = min(1.8, 1.12 + abs(shift)*.7 + max(0.,width-SIGMA))
    for half in (t < 0, t >= 0):
        check = use & half & (abs(d) <= spread)
        if check.sum() < 5 or np.mean(reliable[check]) < .63:
            return
        if (np.mean(gain[check]) < max(1.25, .65*noise) or
                np.mean(gain[check]>.8) < .31):
            return
    # Only real transitions with good support on either side of a stroke
    # can authorize a correction on the stroke itself.
    close = reliable & (abs(d) <= 1.45)
    if close.sum() < 10:
        return
    left = np.searchsorted(t[close], t-.65) - np.searchsorted(t[close], t-8.)
    right = np.searchsorted(t[close], t+8.) - np.searchsorted(t[close], t+.65)
    bridge = (left >= 4) & (right >= 4)
    strong = np.median(abs(error[use])) < max(1.8, 1.22*noise)
    if not strong:
        bridge[:] = False
    return new, use, bridge


def fit_transition(x, light, obs, alpha, noise):
    """Robust fit in source units, shared by two-sided and exterior fits."""
    shift, width = 0., SIGMA
    for step in range(5):
        z = (x-shift) / width
        residual = obs - light * _transition(x, shift, width, alpha)
        slope = alpha*light*np.exp(-.5*z*z) / (width*np.sqrt(2.*np.pi))
        jac = np.stack((slope, slope*z), axis=1)
        scale = max(3.5, 2.2*noise, 23.*(.52**step))
        weight = jac.T / (1. + (residual/scale)**2)
        delta = np.linalg.solve(weight@jac + np.diag([120.,210.]), weight@residual)
        shift = float(np.clip(shift + delta[0], -.9, .9))
        width = float(np.clip(width + delta[1], .24, 1.28))
        if np.max(abs(delta)) < .0004:
            break
    return shift, width


def _echo(d, t, raw, base, pred, noise, alpha, valid, guarded):
    """Cross-predict a recurring two-sided ripple in the source.

    Neighbours with similar normal distances vote on the transfer error.
    Leave a gap around each tested position, so it cannot vote for itself.
    An isolated line or a genuine one-sided shadow supplies no such pair.
    """
    nominal = _transition(d, 0., SIGMA, alpha)
    err = raw - pred*nominal
    active = valid & ~guarded & (abs(d)<2.2) & (pred>90.) & (abs(err)<34.)
    bright = active & (d<-.17) & (d>-1.6) & (err>max(1.15, .68*noise))
    dark = active & (d>.12) & (d<1.98) & (err < -max(2.2,.95*noise))
    if min(bright.sum(),dark.sum()) < 4:
        return
    for half in (t<0, t>=0):
        if (min((bright&half).sum(),(dark&half).sum()) < 2 or
                (bright&half).sum() < .2*(active&half&(d<0)).sum() or
                (dark&half).sum() < .2*(active&half&(d>0)).sum()):
            return
    ids = np.flatnonzero(active)
    a, b = d[ids], t[ids]
    normal = abs(a[:,None] - a)
    along = abs(b[:,None] - b)
    peers = (along>1.45) & (along<15.) & (normal<.42)
    w = np.exp(-.5*(normal/.23)**2) * peers
    response = err[ids] / pred[ids]
    mass = w.sum(1)
    bias = (w@response)/np.maximum(.01,mass)
    # Predicting raw absorption from another part of this edge must beat
    # the nominal profile for most peers on BOTH sides of the contour.
    use = (mass>=2.25) & (abs(bias)>.004)
    delta = pred[ids]*bias
    residual = abs(err[ids]-delta)
    for flank in (a<0, a>0):
        check = use & flank
        if check.sum()<4 or np.mean(residual[check]<abs(err[ids][check]))<.62:
            return
    transfer = nominal[ids] + bias
    good = (use & (transfer>.18) & (transfer<1.14) &
            (residual<np.maximum(2.8+noise, .54*abs(delta))) &
            (abs(base[ids]-pred[ids])<62.))
    new = base.copy()
    new[ids] = raw[ids] / np.maximum(.18,transfer)
    keep = np.zeros_like(active)
    keep[ids] = good
    if keep.sum()>=6:
        return new, keep, np.zeros_like(active)


def _window(t, d, raw, base, alpha, guarded, valid):
    # Fit a separate local gradient from the fully covered/uncovered
    # shoulders. The center strip never participates in this prediction.
    shoulder = np.where(d<0., raw, raw/(1.-alpha))
    samples = np.where(valid, shoulder, 0.)
    fit = flat_seam._background(t, d, samples, minimum=6)
    if fit is None:
        return
    pred, _, noise, good = fit
    if noise > 10.:
        return
    local = ((flat_seam._support(t,good&(d<0.),3.25)>=3) &
             (flat_seam._support(t,good&(d>0.),3.25)>=3))
    permitted = valid & (local | guarded)
    model = _smooth(d,t,raw,base,pred,noise,alpha,permitted)
    optical = model is not None
    if model is None:
        model = _echo(d,t,raw,base,pred,noise,alpha,permitted,guarded)
    if model is None:
        return
    new, use, bridge = model
    # Disconnected tone changes and shadow boundaries must not be used
    # to restore a line in the absence of a common local background.
    if abs(np.median(shoulder[good&(d<0)])-np.median(shoulder[good&(d>0)]))>14.:
        bridge[:] = False
    return new, use, bridge, np.minimum(255.,pred), noise, optical

def analyze(patch, protected, short, stats):
    """Reduce overlapping, confidence-weighted predictions to one per pixel."""
    result = []
    checked = accepted = 0
    contour, alpha = patch.contour, patch.opacity
    if contour is not None and .08 < alpha < .93:
        for side in contour.sides:
            support = short.get(side.index,side)
            t, d = support.t, support.d
            if t.size < 38 or np.ptp(t)<5. or d.max()<=2.45:
                continue
            pos = support.y, support.x
            allowed = patch.owned[pos] & (abs(d)<2.2) & (abs(d-patch.dist[pos])<.02)
            if not allowed.any():
                continue
            raw = patch.raw[pos].astype(float)
            base = patch.base[pos].astype(float)
            valid = contour.valid[pos]
            if contour.border_fixed is not None:
                valid &= ~contour.border_fixed[pos]
            guards = protected[pos]
            total, mass, power, tone, scale, bridge, physical = np.zeros((7,len(t)))
            width = min(float(np.ptp(t)),28.)
            centers = np.linspace(t[0]+width/2.,t[-1]-width/2.,
                                  1+int(np.ceil((np.ptp(t)-width)/10.)))
            for mid in centers:
                idx = slice(np.searchsorted(t,mid-.5*width-1e-6),
                            np.searchsorted(t,mid+.5*width+1e-6))
                if not allowed[idx].any():
                    continue
                checked += 1
                local = t[idx] - mid
                fit = _window(local,d[idx],raw[idx],base[idx],alpha,guards[idx],valid[idx])
                if fit is None:
                    continue
                accepted += 1
                proposal, use, cross, ref, noise, monotone = fit
                w = (.20+.80*unit(1.-abs(local)*2./width))*use
                mass[idx] += w
                total[idx] += w*proposal
                power[idx] += w*proposal**2
                tone[idx] += w*ref
                scale[idx] += w*noise
                bridge[idx] += w*cross
                physical[idx] += w*monotone
            take = allowed & (mass>.01)
            if not take.any():
                continue
            norm = mass[take]
            candidate = total[take]/norm
            spread = np.sqrt(np.maximum(0.,power[take]/norm-candidate**2))
            confidence = unit((6.-spread)/4.)
            optical = physical[take]>.92*norm
            ink = optical & (bridge[take]>.68*norm)
            result.append(Evidence(tuple(a[take] for a in pos), candidate, tone[take]/norm,
                                   scale[take]/norm, confidence, optical, ink))
    stats.update(flat_optics_checked=checked, flat_optics_accepted=accepted)
    audit.record('flat_optics')
    if not result:
        audit.reason('flat_optics','optics_clean' if checked else 'optics_short')
    return result


def resolve(patch, current, candidates, protected, stats):
    """Use source transmission for ink and the lower-error estimate on a fill."""
    count = ink_count = rejected = 0
    result = current
    for evidence in candidates:
        pos, target = evidence.pos, evidence.reference
        value, prior = current[pos], patch.base[pos]
        new = np.clip(evidence.estimate,0.,255.)
        sigma = evidence.noise
        # A dark outlier may not have survived the stroke detector on a
        # misregistered edge. Never replace it with the surrounding paper.
        line = protected[pos] | (abs(new-target)>np.maximum(11.,3.*sigma))
        untouched = np.rint(prior)==np.rint(value)
        eligible = evidence.stroke & (evidence.confidence>.82)
        # Ink retains its raw contrast. The local plane is not used in the
        # inversion and a prior, unrelated edit is not silently discarded.
        ink = line & eligible & (untouched | (abs(value-prior)<2.))
        # A fitting or smoothing pass must be demonstrably better than
        # the other choices. Small differences stay with the existing pass.
        old_err, fit_err = abs(value-target), abs(new-target)
        gain = old_err-fit_err
        fill = ~line & (gain>np.maximum(.72, .45*sigma))
        fill &= (abs(prior-target) >= fit_err-.5) & (evidence.confidence>.25)
        valid = ink | fill
        precise = fill & (sigma <= 2.4) & (fit_err <= 2.8) & (evidence.confidence > .89)
        weight = evidence.confidence * np.where(evidence.optical, 1., np.where(precise, .97, .78))
        move = (new-value)*weight
        # Paired residuals have a weaker model than a monotone inversion.
        # A ceiling prevents them from flattening real changes of tone.
        limit = np.where(evidence.optical, 110., np.where(precise, 46., 15.))
        corrected = np.clip(value + np.clip(move,-limit,limit),0.,255.)
        changed = valid & (np.rint(corrected)!=np.rint(value))
        rejected += int((~valid & (abs(new-value)>.5)).sum())
        if not changed.any():
            continue
        if result is current:
            result = current.copy()
        result[tuple(a[changed] for a in pos)] = corrected[changed]
        count += int(changed.sum())
        ink_count += int((ink&changed).sum())
    stats.update(flat_resolve_pixels=count, flat_resolve_ink=ink_count,
                 flat_resolve_rejected=rejected)
    if count==0:
        audit.reason('flat_resolve','optics_conflict' if rejected else
                     ('optics_clean' if candidates else 'optics_short'))
    return result
