"""Recover a frequency proposal from otherwise discarded local votes.

The proposal never participates in page statistics, metering or the initial
inversion. It still needs independent evidence on the original samples.
"""
import numpy as np

from adaptive_screen import Lattice


class WeakVotes:
    def __init__(self):
        self.tiles = {}
        self.size = None

    def add(self, left, top, size, vote):
        # Clamping near a page edge can put two centers on the same tile.
        self.tiles.setdefault((left, top), vote)
        self.size = size

    def propose(self):
        votes = [(pos, *v) for pos,v in self.tiles.items()
                 if v is not None and v[1]>=.005]
        if len(votes)<3:
            return None
        coords = np.asarray([v[0] for v in votes])
        waves = np.asarray([v[1] for v in votes])
        scores = np.asarray([v[2] for v in votes])
        tol = .42/self.size
        # Equivalent FFT peaks can be conjugated or ordered differently.
        # Align both directions before taking a component-wise median.
        remaining = np.ones(len(votes),bool)
        candidates = []
        for i in np.argsort(-scores,kind='stable'):
            if not remaining[i]:
                continue
            ref = waves[i]
            def align(pairs):
                signs = np.where((pairs*ref).sum(axis=2)<0.,-1.,1.)
                aligned = pairs*signs[:,:,None]
                return aligned, np.max(abs(aligned-ref),axis=(1,2))
            direct,d1 = align(waves)
            swapped,d2 = align(waves[:,::-1])
            group = remaining & (np.minimum(d1,d2)<tol)
            remaining[group] = False
            if group.sum()<3 or np.max(np.ptp(coords[group],axis=0))<self.size/2.:
                continue
            aligned = np.where((d1<=d2)[:,None,None],direct,swapped)
            center = np.median(aligned[group],axis=0)
            if np.max(abs(aligned[group]-center))>=tol:
                continue
            candidates.append((center,group))
            if len(candidates)>1:
                return None
        if not candidates:
            return None
        center,group = candidates[0]
        if scores[group].sum()<.58*scores.sum():
            return None
        return Lattice(tuple(tuple(map(float,row)) for row in center),
                       int(group.sum()),len(self.tiles))
