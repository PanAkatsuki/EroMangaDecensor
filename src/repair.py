"""页面测量、反算基础函数、逐框调度和最终合成。"""
import edge_clean
import split_tone
import blend
import strokes
import surfaces
import numpy as np
from restoration.sampling import (
    SIGMA, OFFSETS, unit, mean,
    std, cdf, geometry, side_info,
    exposure, refine_edges, seam_correction, screen_period,
    opacity_prior, local_patch,
)
from restoration.integer_screen import (
    noise_scale, phase_filter, match_dots, dense_screen,
    local_continuity, shade_samples, balance_shading, finish_shading,
    residual_strip, refine_shading,
)
from restoration.sampling import invert
from restoration.integer_screen import filter_integer


def solve(raw,bar,prior,manual,step,fine=True,report=None,split=False,amount=100,legacy=None,refine_lines=100,calibrated=None,*,observe=None):
    if report is None:report={}
    sides,normals,window=geometry(raw.shape,bar)
    dist=np.minimum.reduce(sides)
    alpha,slope=exposure(raw,sides,normals,window,prior)
    if calibrated is not None:
        alpha,slope=calibrated,0.
    if manual is not None:
        alpha,slope=manual,0.
    if alpha==0:
        if observe:observe('inverse',raw)
        return raw.copy(),window,0.
    if split and not step and manual is None and calibrated is None:
        adjusted=split_tone.guard_opacity(raw,dist,alpha)
        if adjusted!=alpha:
            report['original_opacity']=float(alpha)
            alpha,slope=adjusted,0.
    mask,params=refine_edges(raw,sides,normals,window,alpha)
    inv=invert(raw,sides,normals,mask,alpha,slope)
    if observe:observe('inverse',inv)
    legacy_area=(dist>=-legacy) if legacy is not None else None
    if step:
        clean=filter_integer(inv,sides,normals,dist,mask,step,alpha,manual,fine,report)
    elif split:
        clean=split_tone.restore_band(raw,inv,window,mask,sides,normals,params,alpha,report)
        if observe:observe('split_band',clean)
        if amount:
            extra=blend.finish(raw,clean,window,sides,normals,alpha,report)
            if observe:observe('split_blend',extra)
            if refine_lines and not report.get('detail_skipped'):
                extra=strokes.adjust(raw,extra,dist,window,alpha,report,sides,normals,refine_lines)
                if observe:observe('split_lines',extra)
            previous=np.where(legacy_area,clean,raw) if legacy is not None else clean
            clean=previous if report.get("detail_skipped") else previous+(extra-previous)*(amount/100.)
            if report.get('rim_candidates') or report.get('stroke_pixels'):
                window=np.where((window<=0)&(abs(clean-raw)>.01),.00016,window)
    else:
        # 无可靠网点时保留反算细节，不强行套用某个周期。
        clean=inv
    if legacy is not None and (step or not split or not amount):
        window=np.where(legacy_area,window,0.)
    baseline=np.where(window>0,clean.clip(0,255),raw)
    if observe and (step or (split and amount)):
        observe('split_merge',baseline)
    return baseline,window,float(alpha)


def restore(image,regions,split=True,blend_enabled=True,lines=True,classic=False,*,block_type=None,clean_strength=edge_clean.DEFAULT,surface=surfaces.DEFAULT,pipeline=surfaces.CURRENT_FLOW,algorithm=None):
    """Preserve the pre-v2 Python API and route all desktop jobs through one plan."""
    from restore_flow import Options
    from restoration.page import PagePlan, render
    plan = PagePlan.prepare(regions, algorithm, surface, block_type, pipeline)
    return render(image, plan, Options(split, blend_enabled, lines, classic, clean_strength))
