"""色块反算。两种色块都返回灰度、覆盖率和实际不透明度，保留分区前景保护信息。"""
from dataclasses import dataclass
import numpy as np
import engine55
import screen_balance
import small_tone
import pixel_trace as audit


@dataclass
class Inversion:
    pixels: np.ndarray
    coverage: np.ndarray
    opacity: float
    profile: tuple | None = None
    strength: int = 0
    base_opacity: float | None = None
    edge_prior: tuple | None = None
    release: np.ndarray | None = None
    edge_params: tuple = ()

    def editable(self, raw):
        # 分区判为前景的原像素不参与后续的纹理和公共修正。
        if self.profile is not None:
            return np.where(self.pixels == raw, 0., self.coverage)
        return self.coverage


def uniform(frame):
    # 有可靠网格时保留按网纹校准曝光与柔边的能力。
    r = frame.box
    seed = small_tone.fallback(frame)
    if frame.v2 and frame.mode=='flat':
        import flat_meter
        seed=flat_meter.check(frame,seed)
    if frame.balanced:
        import inner_tone, surfaces
        keep = frame.keep if frame.mode==surfaces.GRID and not inner_tone.changed(r) else None
        samples = []
        block = Inversion(*screen_balance.solve(frame.raw, frame.bar, seed, r.override,
                            frame.grid, frame.report, edge_keep=keep, edge_prior=samples))
        if keep is not None and block.opacity>0.:audit.record('calibrate')
        if samples:
            block.edge_prior = samples[0]
        return block
    def invert(override):
        params=[]
        result=engine55.solve(frame.raw, frame.bar, seed, override,
                              frame.integer_step, getattr(r, 'fine', True), frame.report,
                              edge_params=params)
        return Inversion(*result,edge_params=tuple(params))

    block=invert(r.override)
    if frame.v2 and frame.mode=='flat' and r.override is None:
        import flat_feedback
        revised=flat_feedback.calibrate(frame, block)
        if revised != block.opacity:
            # Repeat the inverse from the source. Never scale clipped pixels.
            block=invert(revised)
    return block


def edged(frame):
    from edge_pipeline import Plan
    return Plan.choose(frame).restore(frame)


def solve(frame):
    if not frame.uniform:
        return edged(frame)
    block=uniform(frame)
    if frame.v2 and block.opacity>0.:
        import adaptive_border
        if audit.active() is not None:
            anchor=block.pixels
            if block.edge_prior is not None:
                pos,values=block.edge_prior
                anchor=anchor.copy()
                anchor[pos]=values
            audit.record('inverse',anchor)
        block=adaptive_border.analyze(frame,block)
    return block
