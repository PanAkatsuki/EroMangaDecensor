"""Shared stage ownership and routing for uniform halftone restoration.

Stages own decisions and previews. The order of writes remains temporal:
some measurements must see the unfiltered input, e.g. paired edges.
"""
from dataclasses import dataclass
import numpy as np
from restoration.strategy import Footprint

GROUPS = {
    'metering': ('meter','small','narrow_meter','peer_meter'),
    'analysis_grid': ('detect','peer','local','paired_check'),
    'base': ('inverse','ink','polygon'),
    'texture': ('phase_strength','phase','tone','contrast','secondary','strip','verify','phase_commit','line_screen'),
    'rim': ('calibrate','edge_inverse','segment','phase_rim','initial','pale','narrow',
            'gradient','paper_rim','paired','band','tone_rim','balance_rim','dark_rim','line_rim'),
    'paper': ('white','noisy','corner','span','halo','fallback','fallback_edge',
              'fallback_tone','fallback_spot'),
    'finish': ('chroma',),
}
OWNER = {k:g for g,keys in GROUPS.items() for k in keys}
# Timeline records the two real writes. The stage tree groups them together.
PHASE_WRITES = ('phase','phase_commit')
PREVIEWS = dict(GROUPS,adaptive=PHASE_WRITES)
FALLBACK = tuple(k for k in GROUPS['paper'] if k.startswith('fallback'))


@dataclass(frozen=True)
class Reading:
    value: float
    sources: int = 0
    reason: str = ''


def meter(index, boxes, kinds, samples, *, independent):
    """Keep strong box measurements local. The old blend remains for other modes."""
    seed, n, _ = samples[index]
    box = boxes[index]
    if independent:
        if box.override is not None:
            return Reading(seed,reason='manual')
        if n or box.estimate is not None:
            return Reading(seed,reason='known')
    matches = [(a,min(k,600)**2) for j,(kind,(a,k,_)) in enumerate(zip(kinds,samples))
               if kind==kinds[index] and k>15 and abs(a-seed)<.032
               and (not independent or (j!=index and boxes[j].override is None
                                        and tuple(boxes[j].center())!=tuple(box.center())))]
    if not matches:
        return Reading(seed,reason='no_ref')
    matches.sort()
    mass=np.cumsum([v for _,v in matches])
    value=matches[int(np.searchsorted(mass,mass[-1]/2.))][0]
    if independent and any(abs(a-value)>.016 for a,_ in matches):
        return Reading(seed,reason='peer_conflict')
    return Reading(value+(seed-value)*min(.25,(n/850.)**2),len(matches))


class PagePatterns:
    """Separate reliable detections, weak proposals and independent fallback references."""
    def __init__(self):
        self.weak={}
        self.local={}
        self.peers=[]
        self.references=[]
        self.edge_references=[]
        self.confirmed=set()

    def collect(self,index,box,grid,weak):
        location=tuple(map(float,box.center()))
        if grid is not None and grid.votes>=4:
            self.references.append((location,grid))
        if weak:
            self.weak[index]=(weak[0],location)
        elif weak is not None and grid is not None and grid.votes>=max(4,.5*grid.windows):
            self.peers.append((location,grid))

    def confirm(self,settings,measurements):
        if self.weak:
            from page_screen import confirm
            confirm(self.weak,self.peers,settings,measurements)
            self.confirmed = {i for i in self.weak if settings[i][2] is not None}
        self.references=tuple(self.references)

    def attach(self,frame,index,fallback):
        frame.screen.peer = index in self.confirmed
        frame.screen.fallback = fallback
        if frame.grid is not None:return
        if index in self.weak:frame.weak_grid=self.weak[index][0]
        if fallback and frame.box.override!=0:
            frame.phase_references=self.references
            frame.local_candidate=self.local.get(index)


@dataclass(frozen=True)
class FinishPlan:
    """One decision for competing end-of-pass corrections. No user-visible settings."""
    single: bool
    thin: bool
    strip: bool
    last: str

    @classmethod
    def choose(cls,frame,fits,phase_fits):
        report=frame.report
        single=frame.grid is not None and len(fits)==1
        thin=frame.footprint.narrow
        flat=not fits and frame.grid is None
        strip=thin and flat and frame.weak_grid is not None
        last=''
        if single:
            last='paired' if frame.screen.paired else 'band'
            if not phase_fits and last=='band' and min(frame.bar[3:])<6.5:
                import micro_strip
                if micro_strip.eligible(frame):
                    last='micro'
                    thin=True
        elif (flat and frame.weak_grid is None and frame.screen.fallback
              and not report.get('screen_local_pixels')):
            last='fallback'
        return cls(single,thin,strip,last)


def narrow_candidate(sides):
    return Footprint.measure(sides).narrow


@dataclass(frozen=True)
class BoxPlan:
    prior: float
    samples: int
    step: float
    settings: tuple
    reading: Reading
    weak: bool

    def describe(self,trace,box):
        import inner_tone
        grid=self.settings[2]
        trace.facts.update(samples=self.samples,raw_prior=self.prior,has_grid=grid is not None,
                           grid_period=grid.period if grid is not None else None,
                           weak=self.weak,custom=inner_tone.changed(box),
                           prior=self.reading.value,near=self.reading.sources)
        if self.reading.sources:
            trace.record('peer_meter')
        elif self.reading.reason:
            trace.reasons['peer_meter']=self.reading.reason


def analyze_page(gray,regions,kinds,surface,*,by_algorithm=False):
    """Freeze local readings and grid evidence before any box writes to the page."""
    import inner_tone
    import surfaces
    from restoration.sampling import local_patch, geometry, opacity_prior, screen_period
    measurements=[]
    settings=[]
    patterns=PagePatterns()
    for r,kind in zip(regions,kinds):
        if kind=='color':
            measurements.append((0.,0,0))
            settings.append((None,False,None,{}))
            continue
        requested=surfaces.requested(r,surface)
        # 共用矩形采样位置。内框加点或小范围改形不影响本框和同页其他框的先验。
        if np.prod(r.extent()*2+66)>1200000:
            measurements.append((r.estimate if r.estimate is not None else .48,0,-1))
            settings.append((requested,False,None,{}))
            continue
        data,local,_,_=local_patch(gray,r.rect())
        sides,normals,_=geometry(data.shape,local)
        seed,n=opacity_prior(data,sides,normals,r.estimate)
        diagnostics={}
        # Narrow single boxes can independently verify a weak spectrum.
        # Retain the candidate without using it to estimate opacity.
        footprint = Footprint.measure(local[3:])
        eligible = (kind=='uniform' and requested==surfaces.GRID
                    and r.override!=0 and not inner_tone.changed(r))
        weak=[] if eligible and (len(regions)>=3 or footprint.narrow) else None
        proposals=[] if eligible and footprint.compact else None
        step,fallback,grid=surfaces.measure(data,requested,screen_period,sides,diagnostics,
                                            weak=weak,proposals=proposals)
        if by_algorithm and requested==surfaces.GRID and grid is not None and grid.votes>=4:
            # Geometry changes disqualify an interior vote, but the frequency
            # is still a proposal for independent sampling at another edge.
            patterns.edge_references.append((tuple(map(float,r.center())),grid))
        if grid is None and proposals and not weak:
            # Keep unverified frequencies out of peer voting and metering.
            patterns.local[len(settings)]=proposals[0]
        if eligible:
            patterns.collect(len(settings),r,grid,weak)
        measurements.append((seed,n,step))
        settings.append((requested,fallback,grid,diagnostics))
    patterns.confirm(settings,measurements)
    # A manually selected flat patch must not influence the exposure of a
    # halftone box, even on a mixed page. Color uses its own palette.
    groups=[setting[0] for setting in settings] if by_algorithm else kinds
    if by_algorithm:
        # The initial blend and the later Flat consensus must both ignore
        # hand-set boxes when choosing an automatic exposure.
        groups=[('manual',i) if group==surfaces.DEFAULT and regions[i].override is not None
                else group for i,group in enumerate(groups)]
    plans=[]
    for i,((seed,n,step),setting) in enumerate(zip(measurements,settings)):
        if kinds[i]=='color':
            plans.append(None)
            continue
        independent=kinds[i]=='uniform' and setting[0]==surfaces.GRID
        # A strong Flat measurement belongs to the current contour. Reserve
        # cross-box evidence for uncertain signals and the explicit peer check.
        if by_algorithm and setting[0] == surfaces.DEFAULT:
            independent = n >= 16 or (regions[i].estimate is not None and n > 0)
        reading=meter(i,regions,groups,measurements,independent=independent)
        plans.append(BoxPlan(seed,n,step,setting,reading,setting[2] is None and i in patterns.weak))
    return plans,patterns


def choose_lift(base,candidates,*,eligible=None):
    """A single winner per pixel on paper, even when several tests agree.

    Candidate images share one baseline. Keep ties in the original branch order.
    """
    out=np.maximum.reduce(candidates)
    if eligible is not None:out=np.where(eligible,out,base)
    return out
