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
    for pos,extra in frame.interior_updates:
        previous=delta[pos]
        conflict[pos]|=previous*extra<0.
        # Same direction: retain the more conservative estimate.
        delta[pos]=np.where((previous==0.)|(np.abs(extra)<np.abs(previous)),extra,previous)
    regular=delta!=0.
    fill=np.zeros_like(free)
    for pos,anchor,weight,extra in frame.gap_updates:
        candidate=weight*extra
        valid=(abs(reference[pos]-anchor)<.001)&free[pos]&~regular[pos]&~fill[pos]
        target=tuple(axis[valid] for axis in pos)
        delta[target]=candidate[valid]
        fill[target]=True
        if trace is not None:
            trace.add_phase_weight(target,weight[valid])
    accepted=free & ~conflict & (regular|fill)
    out=pixels.copy()
    out[accepted]=np.clip(reference[accepted]+delta[accepted],0.,255.)
    changed=np.rint(out)!=np.rint(pixels)
    report.update(phase_regular_pixels=int((changed&regular).sum()),
                  phase_gap_pixels=int((changed&fill).sum()),
                  phase_protected_pixels=int((regular&(~free|conflict)).sum()))
    return out
