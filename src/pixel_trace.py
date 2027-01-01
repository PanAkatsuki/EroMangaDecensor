"""Opt-in pixel audit. Runs in a separate context, never in preview reports or exports."""
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
from halftone_pipeline import PREVIEWS, GROUPS, OWNER, PHASE_WRITES


# The diagnostic worker sets this for a single call of repair.restore. Every
# other thread sees None, even if a batch export runs at the same time.
current = ContextVar('pixel_audit', default=None)


def active():
    trace = current.get()
    return trace if trace is not None and trace.tracking else None


def record(name, pixels=None, part=None):
    trace = active()
    if trace is not None:
        trace.record(name,pixels,part)


def color_step(name,pixels):
    """Record RGB snapshots in the solver's coordinates, before overlap arbitration."""
    trace=active()
    if trace is None:return
    before=trace.color_state
    after=before.copy()
    if trace.crop is not None:
        source,target=trace.crop
        after[target]=np.clip(np.rint(pixels[source]),0,255).astype('uint8')
    trace.record_rgb(name,before,after)
    trace.color_state=after


def apply(name, operation, *args, **kwargs):
    """Record the output of this specific operation before the next one runs."""
    pixels = operation(*args, **kwargs)
    record(name, pixels)
    return pixels


def facts(**values):
    trace = active()
    if trace is not None:
        trace.facts.update(values)


def reason(name, key):
    """Record a decision at the branch itself, without changing the repair report."""
    trace = active()
    if trace is not None:
        trace.reasons.setdefault(name,key)


def patch(region,keep):
    trace = active()
    if trace is not None:
        trace.map_patch(region,keep)


@dataclass
class Change:
    indices: np.ndarray
    before: np.ndarray
    after: np.ndarray

    @property
    def count(self):
        return len(self.indices)

    def values(self, index):
        pos = np.searchsorted(self.indices,index)
        if pos<self.count and self.indices[pos]==index:
            return self.before[pos],self.after[pos]


class Audit:
    def __init__(self,index):
        self.index=index
        self.tracking=False
        self.steps={}
        self.checks=set()
        self.history=[]
        self.facts={}
        self.reasons={}
        self.pre_color=None
        self.chroma_ran=False
        self.phase_weights=None
        self.deferred=None
        self.flat_verdict=None
        self.mild_halo=None
        self.configure('uniform')

    def configure(self,kind):
        self.flat=kind=='flat'
        self.color=kind=='color'
        self.edged=kind=='edge'
        if self.color:
            import color_steps
            self.groups,self.owner=color_steps.GROUPS,color_steps.OWNER
            self.previews=self.groups
        elif self.edged:
            import edge_pipeline
            self.groups,self.owner=edge_pipeline.GROUPS,edge_pipeline.OWNER
            self.previews=dict(self.groups,adaptive=PHASE_WRITES)
        elif self.flat or kind=='grid':
            import v2_steps
            self.groups,self.owner,self.previews=v2_steps.layout(self.flat)
        else:
            self.groups,self.owner,self.previews=GROUPS,OWNER,PREVIEWS

    def start_phase(self,shape):
        self.record('phase_strength')
        self.phase_crop=self.crop
        self.phase_weights=np.zeros((2,*shape),dtype='f')

    def add_phase_weight(self,pos,weight,*,primary=False):
        self.phase_weights[0 if primary else 1][pos]=weight

    def defer_phase(self,protected,conflict):
        """Keep the solver's two rejection flags independent, even on the same pixel."""
        if self.crop is None:return
        source,target=self.crop
        if not (protected[source].any() or conflict[source].any()):return
        if self.deferred is None:self.deferred=np.zeros(self.shape,'uint8')
        self.deferred[target]|=protected[source].astype('uint8')
        self.deferred[target]|=conflict[source].astype('uint8')<<1

    def _finish_phase(self):
        """Project evaluated strengths onto owned pixels in the inspector crop."""
        if self.phase_weights is not None:
            weights=np.zeros((2,*self.shape),dtype='f')
            if self.phase_crop is not None:
                source,target=self.phase_crop
                for dest,src in zip(weights,self.phase_weights):
                    dest[target]=src[source]
            weights[:,~self.owned]=0.
            self.phase_weights=weights
            self.facts['phase_weighted']=int(np.count_nonzero(weights.sum(axis=0)>0.))

    def begin(self,index,r,src,gray,weights,info,step):
        self.tracking=index==self.index
        if not self.tracking:
            return
        import polyshape
        self.region=polyshape.bounds(tuple(r.outline()),gray.shape[::-1],pad=10)
        self.top,self.left=(s.start for s in self.region)
        self.original=src[self.region].copy()
        self.gray=gray[self.region].copy()
        self.tone=self.gray.copy()
        self.facts.update(short=min(r.w,r.h),long=max(r.w,r.h),manual=r.override is not None,
                          detector=r.estimate is not None,tiled=step<0)
        self.shape=self.tone.shape
        self.prior=weights[self.region].copy()
        self.crop=None
        if self.color:
            self.color_state=self.original
            self.record('rgb_palette')
            return
        if step>=0:
            self.record('meter')
            if not self.flat:self.record('detect')
        if info.get('page_screen_peers'):
            self.record('peer')

    def map_patch(self,region,keep):
        # Map a padded rectangular patch or a polygon tile to the same
        # global pixel indices. Discard reflected padding and tile overlap.
        source=[]
        target=[]
        self.crop=None
        for roi,sl,k in zip(self.region,region,keep):
            lo=max(roi.start,sl.start)
            hi=min(roi.stop,sl.stop)
            if hi<=lo:
                return
            origin=(k.start or 0)-sl.start
            source.append(slice(lo+origin,hi+origin))
            target.append(slice(lo-roi.start,hi-roi.start))
        self.crop=tuple(source),tuple(target)

    def record(self,name,pixels=None,part=None):
        if name not in self.history:
            self.history.append(name)
        if pixels is None:
            self.checks.add(name)
            return
        self.checks.discard(name)
        self.steps.setdefault(name,[])
        if self.crop is None:
            return
        source,target=self.crop
        old=self.tone[target]
        new=np.clip(np.rint(pixels[source]),0,255).astype('uint8')
        changed=new!=old
        if part is not None:
            changed &= part[source]
        if not changed.any():
            return
        y,x=np.nonzero(changed)
        idx=((y+target[0].start)*self.shape[1]+x+target[1].start).astype('int32')
        self.steps[name].append(Change(idx,old[changed],new[changed]))
        old[changed]=new[changed]

    def mark_mild_halo(self,mask):
        # A sub-count within the existing halo step, also for polygon tiles.
        if self.crop is None:return
        if self.mild_halo is None:self.mild_halo=np.zeros(self.shape,bool)
        source,target=self.crop
        self.mild_halo[target]|=mask[source]

    def polygon_initial(self,a,b):
        self.record_rgb('initial',a,b)

    def record_rgb(self,name,a,b):
        mask=np.any(a!=b,axis=2)
        self.history.append(name)
        self.steps[name]=[Change(np.flatnonzero(mask),a[mask],b[mask])]

    def end(self,result,weights):
        if self.tracking:
            self.written=weights[self.region].copy()
            self.pre_color=result[self.region].copy()
            self.tracking=False

    def finish(self,result,weights):
        # Only count pixels actually won by this box. A later, stronger
        # overlap replaces the earlier edit even if their RGB is identical.
        assigned=self.written>self.prior
        self.owned=assigned&(self.written==weights[self.region])
        self.replaced=assigned&(weights[self.region]>self.written)
        del assigned
        if self.deferred is not None:self.deferred[~self.owned]=0
        if self.flat_verdict is not None:self.flat_verdict[~self.owned]=0
        self.facts['replaced']=int(self.replaced.sum())
        self.facts['owned']=int(self.owned.sum())
        self.image=result[self.region].copy()
        self.layers={}
        owned=self.owned.ravel()
        for name,chunks in self.steps.items():
            if not chunks:
                self.layers[name]=None
                continue
            idx=np.concatenate([c.indices for c in chunks])
            take=np.flatnonzero(owned[idx])
            order=take[np.argsort(idx[take],kind='stable')]
            if not order.size:
                self.layers[name]=None
                continue
            idx=idx[order]
            before=np.concatenate([c.before for c in chunks])[order]
            after=np.concatenate([c.after for c in chunks])[order]
            # Repeated visits by one module use the first input and last output.
            first=np.r_[True,idx[1:]!=idx[:-1]]
            last=np.r_[idx[1:]!=idx[:-1],True]
            a,b=before[first],after[last]
            keep=a!=b if a.ndim==1 else np.any(a!=b,axis=1)
            self.layers[name]=Change(idx[first][keep],a[keep],b[keep])
        if self.mild_halo is not None and self.count('halo'):
            ids=self.layers['halo'].indices
            self.facts['mild_halo_pixels']=int(np.count_nonzero(self.mild_halo.ravel()[ids]))
        self._finish_phase()
        if self.chroma_ran:
            self.rgb('chroma',self.pre_color)
            self.history.append('chroma')
        self.rgb('final',self.original)
        self.steps.clear()
        self._index_writes()
        self._summarize()

    def _index_writes(self):
        """Count later recorded edits, never equate them with a full reversal.

        Work only with owned, rounded changes from individual steps. Group
        previews and the final comparison would count the same writes twice.
        """
        self.later={}
        seen=np.zeros(self.owned.size,bool)
        multiple=seen.copy()
        for name in reversed(self.history):
            layer=self.layers.get(name)
            if not layer or not layer.count:continue
            ids=layer.indices
            repeated=seen[ids]
            self.later[name]=int(repeated.sum())
            multiple[ids]|=repeated
            seen[ids]=True
        self.facts['revisited']=int(multiple.sum())
        self.facts['touched']=int(seen.sum())
        self.order={name:i for i,name in enumerate(self.history,1)}

    def pixel_steps(self,point):
        """Recorded changes in audit order, including changes with zero net RGB."""
        return [name for name,_ in self.pixel(*point)] if point is not None else []

    def _summarize(self):
        """Accumulate signed changes, including interleaved steps, on owned pixels.

        A group preview starts at the first participating value of each pixel.
        Other groups' changes are excluded. Leaf replay retains temporal order.
        """
        self.ran={}
        for group,steps in self.previews.items():
            ran=self.ran[group]=tuple(k for k in self.history if k in steps)
            changes=[self.layers[k] for k in ran if self.count(k)]
            if not changes:continue
            # Polygon edge selection can write RGB even in an otherwise gray
            # stage. Project every native gray write just as the canvas does.
            idx=np.concatenate([v.indices for v in changes])
            ids,first,slot=np.unique(idx,return_index=True,return_inverse=True)
            def rgb(v,values):
                if values.ndim==2:return values
                delta=values.astype('int16')-self.gray.ravel()[v.indices]
                src=self.original.reshape(-1,3)[v.indices]
                return np.clip(src+delta[:,None],0,255).astype('uint8')
            before=np.concatenate([rgb(v,v.before) for v in changes])
            after=np.concatenate([rgb(v,v.after) for v in changes])
            net=np.zeros((ids.size,3),dtype='int16')
            np.add.at(net,slot,after.astype('int16')-before)
            keep=np.any(net!=0,axis=1)
            net=net[keep].clip(-255,255)
            start=np.clip(before[first[keep]],np.maximum(0,-net),np.minimum(255,255-net))
            self.layers[group]=Change(ids[keep],start.astype('uint8'),(start+net).astype('uint8'))

    def rgb(self,name,before):
        changed=self.owned & np.any(self.image!=before,axis=2)
        self.layers[name]=Change(np.flatnonzero(changed).astype('int32'),
                                 before[changed],self.image[changed])

    def count(self,name):
        layer=self.layers.get(name)
        return layer.count if layer else 0

    def pair(self,name):
        """Replay sparse, owned 8-bit writes. Keep other boxes out of the comparison."""
        if name in self.previews:
            ran=self.ran[name]
            if not ran:return None
            first=next((step for step in ran if self.count(step)),ran[0])
            base=self.pair(first)[0]
            layer=self.layers.get(name)
            if not layer or not layer.count:return base,base
            ids=layer.indices
            def project(values):
                pic=base.copy()
                pic.reshape(-1,3)[ids]=values
                return pic
            return project(layer.before),project(layer.after)
        if name=='final':
            result=self.original.copy()
            result[self.owned]=self.image[self.owned]
            return self.original,result
        if name not in self.history:
            return None
        state=self.original.copy()
        dest=state.reshape(-1,3)
        src=self.original.reshape(-1,3)
        gray=self.gray.ravel()
        for step in self.history:
            if step==name:
                before=state.copy()
            layer=self.layers.get(step)
            if layer and layer.count:
                ids=layer.indices
                if layer.after.ndim==2:
                    dest[ids]=layer.after
                else:
                    # Same RGB projection as inner_tone._write. Reapply each
                    # gray level to the original, never accumulate clipped deltas.
                    delta=layer.after.astype('int16')-gray[ids]
                    dest[ids]=np.clip(src[ids]+delta[:,None],0,255)
            if step==name:
                return before,state

    def pixel(self,x,y):
        if 0<=x<self.shape[1] and 0<=y<self.shape[0]:
            for name in self.history:
                layer=self.layers.get(name)
                if layer:
                    pair=layer.values(y*self.shape[1]+x)
                    if pair is not None:
                        yield name,pair


def inspect(image,regions,index,**options):
    import repair
    import bookmode
    import surfaces
    box=regions[index]
    if options.get('algorithm') is None and not box.color_page and (bookmode.requested(box,options.get('block_type','edge')) not in ('uniform','edge')
            or surfaces.requested(box,options.get('surface',surfaces.DEFAULT))!=surfaces.GRID):
        if surfaces.requested(box,options.get('surface',surfaces.DEFAULT))==surfaces.DEFAULT:
            options['algorithm']=options.get('surface',surfaces.DEFAULT)
        else:
            raise ValueError('Use a current restoration algorithm for inspection')
    trace=Audit(index)
    token=current.set(trace)
    try:
        _,reports=repair.restore(image,regions,**options)
        trace.report=reports[index]
        return trace
    finally:
        current.reset(token)
