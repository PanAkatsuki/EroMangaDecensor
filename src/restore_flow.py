"""每个选框的处理顺序。反算 → 网点纹理 → 网点边缘与白底，页面合成由 repair 负责。"""
import pixel_trace as audit
from dataclasses import dataclass, field
import cv2
import numpy as np
import inner_tone
import local_screen
import polyshape as poly
import surfaces
import block_restore
import surface_restore
import finish_restore
from restoration.strategy import Footprint, ScreenState


@dataclass(frozen=True)
class Options:
    split: bool
    blend_enabled: bool
    lines: bool
    classic: bool
    clean_strength: int


@dataclass
class Frame:
    box: object
    raw: np.ndarray
    bar: tuple
    region: tuple
    keep: tuple
    weights: np.ndarray
    seed: float
    step: float
    grid: object
    mode: str
    uniform: bool
    report: dict
    options: Options
    modified: bool = False
    limit: np.ndarray | None = None
    phase_limit: np.ndarray | None = None
    prior_samples: int = 0
    flat_peers: dict = field(default_factory=dict)
    interior_updates: list = field(default_factory=list)
    weak_grid: object = None
    strip_reference: np.ndarray | None = None
    phase_references: tuple = ()
    local_candidate: object = None
    section_pass: tuple | None = None
    local_retry: tuple | None = None
    exterior_grid: object = None
    edge_candidates: tuple = ()
    gap_updates: list = field(default_factory=list)
    rim_contour: object = None
    verified_grid: object = None
    v2: bool = False
    edge_hint: str | None = None
    screen: ScreenState = field(default_factory=ScreenState)
    footprint: Footprint = field(init=False)

    def __post_init__(self):
        self.footprint = Footprint.measure(self.bar[3:])

    @property
    def screen_eligible(self):
        return self.mode == surfaces.GRID and self.uniform and not self.modified

    @property
    def primary_screen(self):
        return self.screen_eligible and self.grid is not None

    @property
    def balanced(self):
        return self.grid is not None and self.mode in surfaces.BALANCED

    @property
    def integer_step(self):
        # 小数周期仅用于二维滤波，避免再次触发旧整数滤波。
        return 0 if self.grid is not None else self.step

    def writable(self, coverage):
        take = coverage[self.keep] > self.weights[self.region]
        if hasattr(self.box, 'outline'):
            take &= poly.raster(self.box.outline(), self.region)
        return take

    def set_limits(self, win):
        r, keep, region = self.box, self.keep, self.region
        uniform, grid, requested = self.uniform, self.grid, self.mode
        limit=None
        phase_limit=None
        modified=self.modified
        if modified or getattr(r,'vertices',None):
            region_mask=np.zeros_like(win,dtype='uint8')
            if modified and uniform and requested==surfaces.GRID:
                # 外框只裁剪最终写回，不让其变成网点取样时的第二条内边。
                region_mask[keep]=poly.raster(r.inner_vertices,region)
            else:
                region_mask[keep]=poly.raster(r.outline(),region)
                if modified:region_mask[keep]&=poly.raster(r.inner_vertices,region)
            # 只加一个共线点会把默认外框也保存成多边形。覆盖范围没变时，
            # 2.6 继续使用相同的矩形基准，避免改变边缘测光。
            same_outer=False
            if (requested in surfaces.INVERSE and uniform and grid is not None
                    and not modified and getattr(r,'independent',False)):
                from dataclasses import replace
                default_outer=replace(r,vertices=()).outline()
                same_outer=np.array_equal(region_mask[keep],poly.raster(default_outer,region))
            if not same_outer:
                clearance=cv2.distanceTransform(region_mask,cv2.DIST_L2,5)
                limit=local_screen.unit((clearance-3.)/1.5)
                if requested in surfaces.CONTINUOUS:
                    phase_limit=local_screen.unit((clearance-.5)/1.65)
        self.limit, self.phase_limit = limit, phase_limit


def process(frame):
    """平涂在反算或分区完成后直接合成。网点即使未检出整框周期，仍检查局部网纹。"""
    audit.patch(frame.region,frame.keep)
    audit.facts(references=len(frame.phase_references))
    block = block_restore.solve(frame)
    if frame.v2:
        if block.opacity<=0:
            audit.record('inverse',block.pixels)
            return block
        frame.modified=inner_tone.changed(frame.box)
        if frame.mode==surfaces.DEFAULT:
            if not frame.modified:
                import flat_restore
                block.pixels=flat_restore.apply(frame,block)
            return block
    if block.opacity <= 0 or (frame.grid is None and frame.mode not in surfaces.LOCAL):
        if frame.uniform:audit.record('inverse',block.pixels)
        return block

    frame.modified = inner_tone.changed(frame.box)
    return _screen(frame, block)


def _screen(frame, block):
    """Measure first, then arbitrate the interior and recheck the real contour."""
    measured = frame.rim_contour if frame.v2 and frame.mode == surfaces.GRID else None
    if frame.mode in surfaces.LOCAL:
        frame.set_limits(block.coverage)
    active = block.editable(frame.raw)
    fits = []
    pixels = surface_restore.screen(frame, block, active, fits)
    frame.screen.fits = tuple(fits)
    block.pixels = finish_restore.restore(frame, block, pixels, active, fits)
    _finish_interior(frame,block,pixels,active,fits)
    if frame.rim_contour is not None:
        block.pixels = finish_restore.final_edges(frame,block,pixels,active,fits)
    if frame.local_retry is not None:
        import phase_local
        block.pixels=audit.apply('verify',phase_local.refine,frame,block,pixels,*frame.local_retry)
    if frame.screen.recheck(frame):
        grid = frame.screen.grid_for_edge(frame) or frame.exterior_grid
        import rim_local
        block.pixels=audit.apply('rim_local',rim_local.refine,frame,block,pixels,active,grid,
                                 recheck=True)
    if measured is not None and measured.responses is not None:
        import side_response
        write=np.zeros_like(active,dtype=bool)
        write[frame.keep]=frame.writable(block.coverage)
        block.pixels=audit.apply('side_response',side_response.finish,
                                 block.pixels,block.coverage,measured,write,frame.report)
    if frame.v2 and frame.mode == surfaces.GRID:
        if frame.screen.short_core:
            import strip_recheck
            block.pixels = strip_recheck.finish(frame,block,pixels,active)
        frame.report['grid_source'] = frame.screen.source(frame)
    return block


def _finish_interior(frame,block,pixels,active,fits):
    """Commit only after all rim and white measurements have finished."""
    if frame.section_pass is not None:
        import phase_screen
        fit,limit,outer = frame.section_pass
        limit *= np.rint(pixels)==np.rint(block.pixels)
        trace = audit.active()
        if trace is not None:
            trace.start_phase(pixels.shape)
        block.pixels = phase_screen.refine(block.pixels,active,[fit],frame.bar,frame.keep,
            block.opacity,limit,frame.report,continuous=True,lite=True,trace=trace,
            verified_strip=True,verified_outer=outer)
        audit.record('phase',block.pixels)
    elif (not fits and not frame.modified
            and frame.grid is None and frame.screen.fallback and 0.<block.opacity<1.):
        import small_grid
        if frame.phase_references or frame.local_candidate is not None or small_grid.can_search(frame):
            import phase_match
            block.pixels = phase_match.refine(frame,pixels,block.pixels,active,block.opacity)
            if frame.local_retry is None:
                audit.record('verify',block.pixels)
    # A stronger interior blend must not change rim, white or contrast estimates.
    if frame.v2 and (frame.interior_updates or frame.gap_updates):
        from texture_commit import commit
        block.pixels=commit(frame,pixels,block.pixels)
        audit.record('phase_commit',block.pixels)
        return
    if frame.interior_updates:
        out = block.pixels.copy()
        for pos,extra in frame.interior_updates:
            prior = out[pos]
            out[pos] = np.clip(prior+extra,0.,255.)
        frame.report['phase_regular_pixels'] = int(np.count_nonzero(
            np.rint(block.pixels)!=np.rint(out)))
        block.pixels = out
        audit.record('phase_commit',out)
    if frame.gap_updates:
        import phase_gaps
        block.pixels = phase_gaps.commit(frame,block.pixels)
        audit.record('phase_commit',block.pixels)
