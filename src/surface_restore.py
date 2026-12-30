"""底图处理。沿用网点模式的局部拟合与同相位滤波，局部网格交给后续阶段复用。"""
import pixel_trace as audit
import adaptive_screen
import screen_balance
import recovery
import surfaces
import local_screen


def screen(frame, block, active, fits):
    requested, grid, report = frame.mode, frame.grid, frame.report
    fixed = block.pixels
    # 相位和噪声的测量必须使用同一份初始参照，避免预先补光改变后续触发条件。
    # 只替换测量副本的边缘样本，校准后的初始反算值保留在 block.pixels 中。
    if block.edge_prior is not None:
        pos,prior=block.edge_prior
        fixed=fixed.copy()
        fixed[pos]=prior
    before_filter=fixed
    if frame.uniform and not frame.v2:audit.record('inverse',fixed)
    lite=requested in surfaces.LITE
    if grid is not None and lite:
        fixed=audit.apply('ink',screen_balance.ink_only,fixed,active,grid,report)
    elif grid is not None:
        module=screen_balance if requested in surfaces.BALANCED else adaptive_screen
        fixed=module.filter_tone(fixed,active,grid,report).clip(0.,255.)
    if requested not in surfaces.LOCAL:
        return fixed
    return _local_pass(frame,block,active,fits,before_filter,fixed)


def _local_pass(frame,block,active,fits,before_filter,fixed):
    """Separate measurements on the baseline from edits on the running image."""
    raw, bar, keep = frame.raw, frame.bar, frame.keep
    requested, grid, report = frame.mode, frame.grid, frame.report
    win, used, limit = block.coverage, block.opacity, frame.limit
    profile, uniform, modified = block.profile, frame.uniform, frame.modified
    lite=requested in surfaces.LITE
    anchor=None
    if not uniform and profile is not None:
        # 分区已经进行了纹理校正。单独取保留前景的几何反算作为内部参考。
        anchor=recovery.maps(raw,*profile[:3],release=block.release)[0]
    phase_fits=fits if requested in surfaces.PHASES else None
    rejected = [] if (requested==surfaces.GRID and uniform and grid is not None
                      and not modified) else None
    weak_votes = None
    if (requested==surfaces.GRID and uniform and not modified and grid is None
            and min(bar[3:])>=15. and 0.<used<1. and report.get('period_fallback')):
        from weak_screen import WeakVotes
        weak_votes = WeakVotes()
    fixed=local_screen.refine(before_filter,fixed,active,grid,used,report,bar,keep,limit,anchor,
                              phase_fits,detect_only=lite,rejected=rejected,weak_votes=weak_votes)
    if weak_votes is not None and not fits and report.get('surface_used')=='flat':
        proposal = weak_votes.propose()
        if proposal is not None:
            frame.local_candidate = proposal
            audit.facts(weak_local=(proposal.votes,proposal.windows,float(proposal.period)))
    audit.record('local')
    audit.facts(fits=len(fits), rejected=len(rejected or ()))
    if requested in surfaces.TONE and uniform and grid is not None:
        import screen_tone
        if not lite:
            fixed=audit.apply('tone',screen_tone.refine,raw,fixed,win,bar,keep,used,grid,report,limit,modified)
        if requested in surfaces.INVERSE and not modified:
            import edge_inverse
            fixed=audit.apply('edge_inverse',edge_inverse.refine,raw,fixed,win,bar,keep,used,grid,report)
    if phase_fits and report['surface_used'] in surfaces.PHASES:
        fixed=_phase_pass(frame,fixed,active,used,phase_fits)
    elif (requested==surfaces.GRID and uniform and not modified and grid is not None
          and not phase_fits and min(bar[3:])<8.):
        # A rotated strip may lose the last row needed by local_screen.
        # Verify the primary grid on raw samples before using it alone.
        import thin_strip
        if thin_strip.compact(bar[3:]):
            import phase_match
            checked=phase_match.verify_raw(frame,active,[grid],'strip_trials')
            if checked[0] is not None:
                audit.facts(fits=1)
                fixed=_phase_pass(frame,fixed,active,used,[grid],checked=checked)
    # Calibrate the residual after filtering. Mixed fits cannot share contrast.
    if lite and grid is not None:
        if uniform:
            import screen_tone
            fixed=audit.apply('tone',screen_tone.refine,raw,fixed,win,bar,keep,used,grid,report,limit,modified)
        if len(phase_fits)==1 and report.get('phase_grids'):
            fixed=audit.apply('contrast',screen_balance.finish_contrast,fixed,active,grid,report)
    if rejected and len(phase_fits)==1:
        import phase_match
        fixed=audit.apply('secondary',phase_match.secondary,frame,before_filter,fixed,active,used,rejected)
    return fixed


def _phase_pass(frame,fixed,active,used,phase_fits,*,checked=None):
    requested, grid, report = frame.mode, frame.grid, frame.report
    bar, keep, limit = frame.bar, frame.keep, frame.limit
    uniform, modified = frame.uniform, frame.modified
    lite=requested in surfaces.LITE
    import phase_screen
    continuous=requested in surfaces.CONTINUOUS
    if requested==surfaces.GRID and uniform and not modified and grid is not None and len(phase_fits)==1:
        import paired_rim
        audit.record('paired_check')
        if paired_rim.candidate(fixed,active,grid,bar,keep,used,report):
            # Ordinary filtering can obscure the location of a one-sided dip.
            frame.strip_reference=fixed.copy()
        else:
            audit.reason('paired_check','strip_rejected')
    phase_limit = frame.phase_limit if continuous else limit
    verified_strip,verified_outer = False,None
    if (requested==surfaces.GRID and uniform and not modified and len(phase_fits)==1
            and not report.get('strip_candidate') and min(bar[3:])<8.):
        import phase_match
        import thin_strip
        if thin_strip.compact(bar[3:]):
            fit,depth,inside,outer = checked or phase_match.verify_raw(frame,active,phase_fits,'strip_trials')
            if fit is not None:
                # Keep the new pass clear of partially covered pixels and
                # let the existing rim and paper passes own the boundary.
                from local_screen import unit
                verified_strip = True
                verified_outer = phase_match._rim(outer,depth,fit.period)
                phase_limit = unit((depth-1.5)/1.6)*inside
                if report.get('strip_phase_sections'):
                    # Let the edge measurements see exactly the same pixels
                    # as before this retry, including the original contrast.
                    frame.section_pass = (phase_fits[0],phase_limit,verified_outer)
                    report.update(phase_grids=[],phase_pixels=0,phase_rim_pixels=0,phase_paper_pixels=0)
                    return fixed
    trace=audit.active()
    if trace is not None:
        trace.start_phase(fixed.shape)
    ordinary = (requested==surfaces.GRID and uniform and not modified and grid is not None
                and len(phase_fits)==1 and min(bar[3:])>=15. and .12<used<.86
                and not report.get('page_screen_peers') and not report.get('strip_candidate'))
    fixed=phase_screen.refine(fixed,active,phase_fits,bar,keep,used,
        phase_limit,report,continuous=continuous,lite=lite,trace=trace,raw_reference=frame.raw,
        verified_strip=verified_strip,verified_outer=verified_outer,
        gap_updates=frame.gap_updates if ordinary else None,
        interior_updates=frame.interior_updates if requested==surfaces.GRID and uniform and not modified else None)
    audit.record('phase',fixed)
    return fixed
