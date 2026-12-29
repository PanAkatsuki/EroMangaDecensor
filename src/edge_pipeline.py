"""Bordered blocks. Keep base inversion, local reconstruction and cleanup independent."""
from dataclasses import dataclass
import numpy as np

import pixel_trace as audit
import recovery
import edge_clean
import small_tone
import surfaces


GROUPS = {
    'edge_meter': ('meter','peer_meter','edge_fit','small','narrow_meter'),
    'edge_grid': ('detect','edge_release','local'),
    'edge_base': ('inverse','split_band','split_blend','split_lines','split_merge'),
    'edge_recovery': ('edge_mix','edge_protect','edge_transition'),
    'edge_detail': ('detail_model','detail_lines','detail_signal','edge_halo','edge_profile',
                    'edge_amount','split_amount','edge_clean'),
    'texture': ('ink','phase_strength','phase','contrast'),
    'edge_finish': ('white','noisy','edge_shape','edge_extend','chroma'),
}
OWNER = {step:name for name,steps in GROUPS.items() for step in steps}


@dataclass(frozen=True)
class Plan:
    method: str
    strength: int
    blend: int
    lines: int
    mix: int
    clean: int
    profile_reason: str

    @classmethod
    def choose(cls,frame):
        r,options=frame.box,frame.options
        method='classic' if options.classic else getattr(r,'method','local')
        strength=getattr(r,'edge_strength',100) if options.split else 0
        mix=getattr(r,'blend_strength',100)
        blend=mix if options.blend_enabled and strength and not frame.step else 0
        lines=getattr(r,'line_strength',100) if options.lines and blend else 0
        reason=''
        if method=='classic':reason='classic'
        elif not strength or not options.blend_enabled:reason='disabled'
        elif r.override is not None and r.override<.18:reason='low_alpha'
        return cls(method,strength,blend,lines,mix,options.clean_strength,reason)

    def measure(self,frame):
        import repair
        r=frame.box
        if self.profile_reason:
            audit.reason('edge_fit',self.profile_reason)
        else:
            sides,normals,_=repair.geometry(frame.raw.shape,frame.bar)
            profile=recovery.calibrate(frame.raw,sides,normals,frame.seed,r.override)
            audit.record('edge_fit')
            if profile is not None:
                if audit.active() is not None:
                    audit.facts(edge_offsets=profile[-1].tolist(),edge_trans=float(profile[0]),
                                edge_confidence=float(profile[4]),edge_samples=int(profile[3]))
                return frame.seed,profile,sides,normals
            audit.reason('edge_fit','no_profile')
        return small_tone.fallback(frame),None,None,None

    def restore(self,frame):
        from block_restore import Inversion
        import repair
        r,raw,bar=frame.box,frame.raw,frame.bar
        report,step,grid=frame.report,frame.step,frame.grid
        legacy=getattr(r,'previous_margin',None)
        fine=getattr(r,'fine',True)
        seed,profile,sides,normals=self.measure(frame)
        actual=r.override
        if profile is not None and actual is None:
            actual=1.-profile[0]
        trace=audit.active()
        observe=trace.record if trace is not None else None
        if trace is not None:
            audit.facts(edge_rect=tuple(r.rect()),edge_method=self.method,edge_strength=self.strength,edge_blend=self.blend,
                        edge_lines=self.lines,edge_mix=self.mix,edge_clean=self.clean,
                        edge_detail=self.method in ('local','adaptive'),edge_split=self.strength>0 and grid is None,
                        edge_profile_ok=profile is not None,edge_step=bool(step),
                        edge_neural=self.method in ('local','v13') and bool(self.mix),
                        edge_use_lines=bool(frame.options.lines and getattr(r,'line_strength',100)))
        fixed,win,used=repair.solve(raw,bar,seed,r.override,frame.integer_step,fine,report,
                    self.strength>0 and grid is None,self.blend,legacy,self.lines,actual,observe=observe)
        report['recovery_method']=self.method
        release=None
        if profile is not None:
            if frame.mode==surfaces.GRID and grid is not None:
                import foreground
                release=foreground.release(raw,profile[0],profile[2],grid,frame.keep)
                report['foreground_released']=int(np.count_nonzero(release)) if release is not None else 0
                audit.record('edge_release')
            fixed,win=recovery.apply(raw,fixed,win,profile,self.method in ('local','v13') and bool(self.mix),
                self.mix/100.,step,report,sides,normals,release=release,
                detail_mode=self.method in ('adaptive','local'),
                lines=bool(frame.options.lines and getattr(r,'line_strength',100)),
                screen=((frame.mode in ('screen','auto') or report['surface_used']=='screen') and fine),
                observe=observe)
        elif self.method!='classic':
            report['profile_skipped']=True
        report.update(line_strength=self.lines,blend_strength=int(self.blend))
        base_alpha=None
        if not step and 0<self.strength<100 and used>0:
            original,_,base_alpha=repair.solve(raw,bar,seed,r.override,step,fine,{},False,0,legacy)
            fixed=original+(fixed-original)*(self.strength/100.)
            audit.record('split_amount',fixed)
        report['split_strength']=int(self.strength if not step else 0)
        if (self.clean and self.method in ('local','adaptive') and profile is not None
                and not step and self.strength and used>0 and self.mix):
            allowed=np.zeros_like(win,dtype=bool)
            allowed[frame.keep]=frame.writable(win)
            previous=fixed
            fixed=audit.apply('edge_clean',edge_clean.clean,previous,raw,profile,sides,normals,allowed,
                              edge_clean.level(self.clean)*self.strength/100.)
            report['edge_clean_pixels']=int(np.count_nonzero(np.rint(fixed)!=np.rint(previous)))
        return Inversion(fixed,win,used,profile,self.strength,base_alpha,release=release)
