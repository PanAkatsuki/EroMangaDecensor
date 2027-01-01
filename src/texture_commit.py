"""Resolve deferred halftone proposals against a single pre-finish reference."""
import numpy as np
import pixel_trace as audit


def commit(frame,reference,pixels):
    """Keep prior edge/paper corrections and merge only compatible texture edits.

    One proposal per coordinate wins even if multiple verified grids overlap.
    Regular estimates already include the sampling confidence. Island estimates
    are weighted here and only fill locations without a regular measurement.
    """
    report=frame.report
    trace=audit.active()
    free=np.abs(pixels-reference)<.001
    delta=np.zeros_like(pixels,dtype=np.float32)
    conflict=np.zeros_like(free)
    # Zero is an abstention, never an instruction to erase another estimate.
    for pos,extra in frame.interior_updates:
        previous=delta[pos]
        conflict[pos]|=previous*extra<0.
        # Same direction: retain the more conservative estimate.
        replace=(extra!=0.)&((previous==0.)|(np.abs(extra)<np.abs(previous)))
        delta[pos]=np.where(replace,extra,previous)
    regular=delta!=0.
    fill=np.zeros_like(free)
    fill_weight = np.zeros_like(delta)
    for pos,anchor,weight,extra in frame.gap_updates:
        candidate = weight*extra
        valid = (abs(reference[pos]-anchor)<.001) & ~regular[pos] & (candidate!=0.)
        previous = delta[pos]
        conflict[pos] |= valid & (previous*candidate<0.)
        # Overlapping islands can come from two grids. Resolve their overlap
        # independently of proposal order, with the same rule as a regular fit.
        replace = valid & ((previous==0.) | (abs(candidate)<abs(previous))
                           | ((candidate==previous) & (weight<fill_weight[pos])))
        delta[pos] = np.where(replace,candidate,previous)
        fill_weight[pos] = np.where(replace,weight,fill_weight[pos])
        fill[pos] |= valid
    if trace is not None:
        trace.defer_phase((regular|fill)&~free,conflict)
        take = fill & free & ~conflict
        if take.any():
            trace.add_phase_weight(take,fill_weight[take])
    accepted=free & ~conflict & (regular|fill)
    out=pixels.copy()
    out[accepted]=np.clip(reference[accepted]+delta[accepted],0.,255.)
    changed=np.rint(out)!=np.rint(pixels)
    report.update(phase_regular_pixels=int((changed&regular).sum()),
                  phase_gap_pixels=int((changed&fill).sum()),
                  phase_protected_pixels=int(((regular|fill)&(~free|conflict)).sum()),
                  phase_conflict_pixels=int(conflict.sum()))
    return out
