"""Ownership and arbitration shared by rectangular and polygonal screen edges."""
import pixel_trace as audit
import numpy as np


def available(contour,write):
    """Keep original reference samples, but never apply the same lift twice."""
    owned=getattr(contour,'border_fixed',None)
    if owned is None:
        return write
    return ~owned if write is None else np.where(owned,0,write)


def arbitrate(contour,grid,prior,segment,phase,local,counts):
    """One candidate owns each changed pixel. Resolve ties on untouched flanks."""
    import phase_rim
    a=np.rint(segment)!=np.rint(prior)
    b=np.rint(phase)!=np.rint(prior)
    overlap=a&b
    use=b&~a
    preserve=np.zeros_like(overlap)
    # Preserve the reliable segment estimate by default. Local-only
    # patches may defer to stronger phase evidence, as in the older path.
    for coords in local:
        use[coords]|=overlap[coords]&(phase[coords]>segment[coords])
    if overlap.any():
        for side in contour.sides:
            pos=side.y,side.x
            conflict=overlap[pos]
            if not conflict.any():
                continue
            width=max(18.,6.*grid.period)
            # Collect evidence on a common lattice for disputed samples only.
            # Never fit the already corrected values to choose a winner.
            for cell in np.unique(np.floor(side.t[conflict]/width)):
                center=(cell+.5)*width
                near=abs(side.t-center)<=.75*width
                y,x=side.y[near],side.x[near]
                fit=phase_rim._model(x,y,side.t[near],side.d[near],prior[y,x],grid)
                if fit is None:
                    continue
                pred,_,noise,_=fit
                if noise>18.:
                    continue
                choice=conflict[near]&(np.floor(side.t[near]/width)==cell)
                old=abs(pred-prior[y,x])
                first=abs(pred-segment[y,x])
                second=abs(pred-phase[y,x])
                # Small differences do not justify overruling the default.
                clear=choice&(abs(first-second)>max(1.,.35*noise))
                use[y[clear],x[clear]]=(second[clear]<first[clear])&(second[clear]<old[clear])
                # Both alternatives can erase a valid contour. Retain the
                # baseline when independent flanks fit it materially better.
                baseline = choice & (old <= noise) & (np.minimum(first, second) > old + max(2., noise))
                preserve[y[baseline], x[baseline]] = True
    use &= ~preserve
    first=np.where(use|preserve,prior,segment)
    result=np.where(use,phase,first)
    up=int(np.count_nonzero(use&(phase>prior)))
    down=int(use.sum())-up
    counts.update(segment_pixels=int(np.count_nonzero(a&~use&~preserve)),
                  phase_edge_pixels=up+down,phase_edge_up=up,phase_edge_down=down,
                  rim_preserved=int(preserve.sum()),rim_contested=int(overlap.sum()),rim_phase_won=int(np.count_nonzero(use&overlap)))
    audit.record('segment',first)
    audit.record('phase_rim',result)
    return result



class EdgeBudget:
    """Protect previous decisions, reusing the initial baseline for every proposal."""

    def __init__(self, contour, allowed, reference, exclusive):
        self.allowed = available(contour, allowed)
        self.reference = reference
        self.exclusive = exclusive

    def remaining(self, pixels):
        if not self.exclusive:
            return self.allowed
        free = np.abs(self.reference - pixels) < .001
        if self.allowed is not None:
            free &= self.allowed > 0
        return free
