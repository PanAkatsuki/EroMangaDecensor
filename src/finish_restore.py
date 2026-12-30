"""网点收尾。矩形在常规窗口内计算，自定义内框在轮廓反算后进入同一边缘流程。"""
import pixel_trace as audit
from halftone_pipeline import FinishPlan
import surfaces
import numpy as np


def available(contour,write):
    """Keep original reference samples, but never apply the same lift twice."""
    owned=getattr(contour,'border_fixed',None)
    if owned is None:
        return write
    return ~owned if write is None else np.where(owned,0,write)


def _choose(contour,grid,prior,segment,phase,local,counts):
    """One candidate owns each changed pixel. Resolve ties on untouched flanks."""
    import phase_rim
    a=np.rint(segment)!=np.rint(prior)
    b=np.rint(phase)!=np.rint(prior)
    overlap=a&b
    use=b&~a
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
    first=np.where(use,prior,segment)
    result=np.where(use,phase,first)
    up=int(np.count_nonzero(use&(phase>prior)))
    down=int(use.sum())-up
    counts.update(segment_pixels=int(np.count_nonzero(a&~use)),
                  phase_edge_pixels=up+down,phase_edge_up=up,phase_edge_down=down,
                  rim_contested=int(overlap.sum()),rim_phase_won=int(np.count_nonzero(use&overlap)))
    audit.record('segment',first)
    audit.record('phase_rim',result)
    return result


def edges(raw, pixels, win, bar, keep, opacity, grid, report, *, polygon=None, depth=None, write=None, contour=None):
    from rim_geometry import Contour
    import segment_rim
    import phase_rim
    if contour is None:
        contour = Contour(raw.shape,keep,bar,grid,polygon,depth)
    counts = {'rim_sides':contour.count}
    if bar is not None and 'edge_fit_px' in report:
        counts['edge_fit_px'] = report['edge_fit_px']
    prior = pixels
    # 两种估计共用反算前的同一份像素。记录局部参照，以便每个位置只采用一次增量。
    local = []
    write=available(contour,write)
    if grid is not None and report.get('v2_algorithm'):
        segment=segment_rim.refine(raw,prior,win,bar,keep,opacity,grid,write,counts,contour=contour,local_samples=local)
        phase=phase_rim.refine(prior,prior,win,bar,keep,opacity,grid,write,counts,contour=contour)
        pixels=_choose(contour,grid,prior,segment,phase,local,counts)
    else:
        pixels = audit.apply('segment',segment_rim.refine,raw,prior,win,bar,keep,opacity,grid,write,counts,contour=contour,local_samples=local)
    if grid is not None and not report.get('v2_algorithm'):
        pixels = audit.apply('phase_rim',phase_rim.refine,prior,pixels,win,bar,keep,opacity,grid,write,counts,contour=contour,local_samples=local)
    counts.pop('edge_fit_px',None)
    for key,value in counts.items():
        if key=='rim_sides':
            report[key]=value
        else:
            report[key]=report.get(key,0)+value
    return pixels


def restore(frame, block, pixels, active, phase_fits):
    mode, grid, report = frame.mode, frame.grid, frame.report
    bar, keep, limit = frame.bar, frame.keep, frame.phase_limit
    win, opacity = block.coverage, block.opacity
    contour = None
    write = None
    if mode==surfaces.GRID and frame.uniform and not frame.modified:
        from rim_geometry import Contour
        contour = frame.rim_contour or Contour(frame.raw.shape,keep,bar,grid)
        frame.rim_contour = None
        if report.get('v2_algorithm'):
            write=np.zeros_like(win,dtype=bool)
            write[keep]=frame.writable(win)
            write=available(contour,write)
        if (grid is None and not phase_fits and frame.weak_grid is None
                and frame.local_candidate is None and block.edge_params
                and report.get('period_fallback') and report.get('surface_used')=='flat'
                and not report.get('screen_local_pixels') and .12<opacity<.86
                and min(bar[3:])>=12.):
            import soft_rim
            candidate=soft_rim.refine(frame,block,pixels,contour)
            pixels=candidate if write is None else np.where(write,candidate,pixels)
            audit.record('initial',pixels)
        reference = pixels
        pixels = edges(frame.raw,reference,win,bar,keep,opacity,grid,report,contour=contour,write=write)
        if block.edge_prior is not None:
            from initial_edge import select
            from edge_bands import rectangle
            from screen_tone import _profile
            bands=rectangle(_profile(frame.raw.shape,bar),bar,report["edge_fit_px"],None,grid)
            pixels = audit.apply('initial',select,bands,block.edge_prior,block.pixels,reference,pixels,report)
    elif (mode in (surfaces.V15, surfaces.V16) and frame.uniform
            and grid is not None and not frame.modified):
        import segment_rim
        prior = pixels
        pixels = audit.apply('segment',segment_rim.refine,frame.raw, prior, win, bar, keep, opacity, grid, limit, report)
        if mode==surfaces.V16:
            import phase_rim
            pixels = phase_rim.refine(prior, pixels, win, bar, keep, opacity, grid, limit, report)

    # 以用户请求的算法决定是否检查白底，网纹证据不足时允许使用空的拟合列表。
    if mode == surfaces.GRID:
        from noisy_paper import restore as paper
    elif mode == surfaces.V14:
        from white_restore import refine as paper
    else:
        return pixels
    fits = phase_fits or ([grid] if grid is not None else [])
    audit.facts(paper_fits=len(fits), flat_route=report.get('surface_used')=='flat')
    before_paper = pixels
    pixels = paper(pixels, active, bar, keep, opacity, fits, limit, report)
    if contour is None:
        return pixels
    # Measure residual halos last so they cannot alter interior tone estimates.
    if grid is not None and len(fits)==1:
        pixels=screen_edges(reference,pixels,win,opacity,grid,contour,report,write)
    if not .12<opacity<.86 or len(fits)>1:
        return pixels
    frame.rim_contour = contour
    return _rectangle_paper(frame,block,pixels,active,fits,reference,before_paper,contour,phase_fits)


def final_edges(frame,block,reference,active,fits):
    """Late grid confirmation cannot change earlier measurements or paper edits."""
    report,pixels=frame.report,block.pixels
    if len(report.get('phase_grids',()))>1 or not all(report.get('strip_phase_sections',())):
        return pixels
    grid=frame.grid
    late=False
    if grid is None:
        grid=frame.verified_grid or (fits[0] if len(fits)==1 else None)
        late=grid is not None
    contour=frame.rim_contour
    write=np.zeros_like(active,dtype=bool)
    write[frame.keep]=frame.writable(block.coverage)
    write=available(contour,write)>0
    if grid is None:
        if not needs_tone_rim(report):
            return pixels
        pixels=tone_edges(reference,pixels,active,contour,report,write)
    elif late:
        import phase_rim
        from rim_geometry import Contour
        # The sampling radius depends on the newly confirmed period.
        contour=Contour(pixels.shape,frame.keep,frame.bar,grid)
        audit.facts(rim_recheck=True,edge_period=float(grid.period))
        allowed=write & (active>0.) & (np.abs(reference-pixels)<.001)
        detail={}
        pixels=audit.apply('phase_rim',phase_rim.refine,pixels,pixels,active,
                           frame.bar,frame.keep,block.opacity,grid,allowed,detail,contour=contour)
        if detail.get('phase_edge_pixels'):
            report.update(detail)
    pixels=remaining_edges(frame.raw,reference,pixels,active,contour,grid,report,write)
    if grid is None and report.get('period_fallback') and not report.get('screen_local_pixels'):
        import line_screen
        pixels=line_screen.refine(reference,pixels,active,frame.bar,contour.valid,write,report)
    return pixels


def remaining_edges(raw,reference,pixels,coverage,contour,grid,report,write):
    """Rectangles and polygon tiles share a single remaining pixel budget."""
    write=available(contour,write)
    if report.get('v2_algorithm'):
        write=(write>0)&(abs(reference-pixels)<.001)
        if not write.any():
            return pixels
    pixels=balance_edges(reference,pixels,coverage,contour,grid,report,write)
    if report.get('v2_algorithm'):
        write=write&(abs(reference-pixels)<.001)
        if not write.any():
            return pixels
    return dark_edges(raw,reference,pixels,coverage,contour,grid,report,write)


def dark_edges(raw,reference,pixels,coverage,contour,grid,report,write):
    import dark_rim
    return audit.apply('dark_rim',dark_rim.refine,raw,reference,pixels,coverage,contour,
                       grid,report,write)


def balance_edges(reference,pixels,active,contour,grid,report,write):
    import balance_rim
    if grid is None:
        audit.facts(balance_tone=True)
    else:
        audit.facts(edge_period=float(grid.period))
    return audit.apply('balance_rim',balance_rim.refine,reference,pixels,active,
                       contour,grid,report,write)


def needs_tone_rim(report):
    return report.get('surface_used')=='flat' and not report.get('micro_phase_pixels')


def tone_edges(reference,pixels,coverage,contour,report,write):
    import tone_rim
    return audit.apply('tone_rim',tone_rim.refine,reference,pixels,coverage,contour,report,write)


def screen_edges(reference,pixels,coverage,opacity,grid,contour,report,write=None):
    """One order for ordinary rectangles and clipped polygon tiles."""
    import pale_rim
    import narrow_rim
    import paper_rim
    args=coverage,opacity,grid,contour,report,write
    pixels=audit.apply('pale',pale_rim.refine,pixels,*args)
    # narrow_rim records its own flat pass before gradient correction.
    pixels=audit.apply('gradient',narrow_rim.refine,reference,pixels,*args)
    return audit.apply('paper_rim',paper_rim.refine,reference,pixels,*args)


def paper_edges(before,pixels,active,pattern,contour,report,limit):
    import paper_halo
    return audit.apply('halo',paper_halo.finish,before,pixels,active,pattern,contour,report,limit)


def _rectangle_paper(frame,block,pixels,active,fits,reference,before_paper,contour,phase_fits):
    """Resolve corner and halo coverage before choosing one final rim strategy."""
    bar, keep, limit = frame.bar, frame.keep, frame.phase_limit
    grid, report, opacity = frame.grid, frame.report, block.opacity
    pattern = fits[0] if fits else frame.weak_grid
    plan=FinishPlan.choose(frame,fits,phase_fits)
    audit.facts(thin=plan.thin,single=plan.single,paired=plan.last=='paired',last_pass=plan.last)
    verified = []
    if plan.strip:
        import narrow_screen
        strip_input = pixels
        pixels=audit.apply('strip',narrow_screen.refine,pixels,active,bar,keep,
                           frame.weak_grid,limit,report,verified)
    near_input=None
    if (plan.thin or plan.single) and min(bar[3:])>=8.:
        import paper_corner
        seed = pattern if plan.thin else grid
        primary=paper_corner.refine(pixels,active,bar,keep,seed,limit,report)
        # When regular sampling misses all corners, wait for the independent
        # paper halo result. Record this step exactly once in the timeline.
        if (primary is pixels and plan.last=='band' and not plan.thin
                and paper_corner.eligible(pixels,active,bar,keep,limit,report)):
            near_input=pixels
        else:
            pixels=primary
            audit.record('corner',pixels)
    pixels=paper_edges(before_paper,pixels,active,pattern,contour,report,limit)
    if plan.strip and not verified:
        audit.reason('narrow','strip_unconfirmed')
    if verified:
        import strip_edge
        if report.get('strip_period_px'):
            frame.verified_grid=frame.weak_grid
        pixels=audit.apply('narrow',strip_edge.refine,strip_input,pixels,active,contour,
                           frame.weak_grid,verified[0],limit,report,original=reference)
    if plan.last=='paired':
        import paired_rim
        return audit.apply('paired',paired_rim.refine,pixels,active,grid,contour,bar,keep,
                           opacity,report,limit,reference=frame.strip_reference)
    if plan.last=='micro':
        import micro_strip
        return audit.apply('strip',micro_strip.refine,frame,reference,pixels,active)
    if plan.last=='band':
        import local_band
        pixels=audit.apply('band',local_band.refine,block.pixels,pixels,active,grid,contour,
                           bar,opacity,report,limit)
        if near_input is not None:
            import near_corner
            import numpy as np
            write=np.zeros_like(active,dtype=bool)
            write[keep]=frame.writable(block.coverage)
            pixels=audit.apply('corner',near_corner.refine,near_input,pixels,active,
                               bar,keep,grid,limit,report,write)
        return pixels
    if plan.last=='fallback':
        import fallback_paper
        return fallback_paper.refine(reference,pixels,active,contour,bar,opacity,limit,report)
    return pixels
