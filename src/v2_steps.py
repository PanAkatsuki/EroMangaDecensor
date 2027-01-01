"""Inspector layouts use the solver's decisions, including rejected samples."""
from halftone_pipeline import GROUPS, PHASE_WRITES
from ui_locale import tr
from diagnostic_words import note

GRID = dict(GROUPS, base=(*GROUPS['base'],'transmission'),
            rim=('border',*GROUPS['rim'],'rim_local','side_response'))
# Group proposals by purpose. The timeline still follows the recorded writes.
FLAT = dict(metering=(*GROUPS['metering'],'flat_meter','flat_feedback'),
            flat_analysis=('flat_lines','flat_optics'),
            base=('inverse','polygon','border','flat_profile','flat_transfer','flat_nominal'),
            rim=('flat_seam','flat_review','flat_corners','flat_strokes','flat_local',
                 'flat_compact','flat_continuity','flat_guided','flat_resolve','flat_balance'),
            flat_fill=('flat_gradient','flat_smooth','flat_paper'),
            finish=('flat_quality','chroma'))

_FLAT_TITLES = {'base':'自适应透过率反算', 'rim':'统一边缘修正', 'finish':'最终质量复核'}


def title(trace, name, word):
    if trace.flat and name in _FLAT_TITLES:
        return tr(_FLAT_TITLES[name])
    return word(name)


def layout(flat):
    groups=FLAT if flat else GRID
    owner={key:group for group,keys in groups.items() for key in keys}
    return groups,owner,groups if flat else dict(groups,adaptive=PHASE_WRITES)


LABELS={
    'transmission':'初始边缘曲线反算',
    'border':'自适应深边反算',
    'rim_local':'局部网格边缘修正',
    'side_response':'逐边自适应复核',
    'flat_meter':'不透明度复核',
    'flat_feedback':'测光反馈校准',
    'flat_lines':'线稿初筛',
    'flat_optics':'边缘透过率拟合',
    'flat_profile':'边缘覆盖率精调',
    'flat_transfer':'跨边透过率校准',
    'flat_nominal':'原始轮廓复核',
    'flat_balance':'双侧底色复核',
    'flat_seam':'细窄边缘修正',
    'flat_compact':'自适应轮廓边缘修正',
    'flat_continuity':'自适应边缘连续性修正',
    'flat_guided':'单侧引导双向修正',
    'flat_analysis':'背景与线稿分析',
    'flat_fill':'内部质量恢复',
    'flat_quality':'逐像素方案复核',
    'flat_tip':'按用途分组，计数为本组净变化。执行顺序见右侧选项。点击画面，在像素记录中查看候选和取舍原因。',
    'flat_gradient':'局部底色与渐变',
    'flat_smooth':'内外噪声匹配',
    'flat_paper':'连通白底校准',
    'flat_review':'边缘残留复检',
    'flat_corners':'角点与短边恢复',
    'flat_strokes':'分级线稿保护',
    'flat_local':'复杂背景边缘复检',
    'flat_resolve':'边缘与线稿联合复核',
    'flat_stages':'平涂模块',
}

METER_REASONS={
    'manual':'使用手动不透明度',
    'stable':'无需校准，保留原值。',
    'insufficient':'参考框或局部样本不足，保留原值。',
    'conflict':'参考值有分歧，保留原值。',
    'adjusted':'复核通过，使用校准值反算。',
    'local':'本框多段测光一致，使用局部校准值反算。',
    'unsupported':'候选不透明度未通过本框验证，保留原值。',
}

FEEDBACK_REASONS={
    'clean':'无需校准，保留原值。',
    'weak':'可靠样本不足，保留原值。',
    'step':'可能存在真实的明暗分界，保留原值。',
    'conflict':'局部验证结果不一致，保留原值。',
    'adjusted':'反馈验证通过，使用新的不透明度反算。',
}


def _meter_stats(r,word):
    parts=[]
    if 'flat_meter_peers' in r:
        parts.append(word('refs',r['flat_meter_peers']))
    if 'flat_meter_segments' in r:
        parts.append(tr('本框测光一致 {0}/{1} 段 · 有效边 {2} 条',
                        r['flat_meter_inliers'],r['flat_meter_segments'],r['flat_meter_sides']))
    if r.get('flat_meter_local') is not None:
        parts.append(tr('局部不透明度 {0}',f"{r['flat_meter_local']:.2%}"))
    if r.get('flat_meter_spread') is not None:
        parts.append(tr('中位绝对偏差 {0} 个百分点',f"{r['flat_meter_spread']*100:.2f}"))
    before,after=r.get('flat_meter_before'),r.get('flat_meter_after')
    if after is not None:
        estimate=f'{after:.2%}'
        if before is not None and before!=after:
            estimate=f'{before:.2%} → {estimate}'
        parts.append(tr('不透明度 {0}',estimate))
        used=r.get('opacity_used')
        if used is not None and f'{used:.2%}'!=f'{after:.2%}':
            parts.append(tr('反算实际使用 {0}',f'{used:.2%}'))
    reason=METER_REASONS.get(r.get('flat_meter_reason'))
    if r.get('flat_feedback_reason')=='adjusted' and r.get('flat_meter_reason') in ('local','adjusted'):
        reason='复核值已交给测光反馈校准。'
    if reason:
        parts.append(tr(reason))
    return parts


def _feedback_stats(r,word,summary=False):
    """A rejected proposal may only have a reason and a few sample counts."""
    parts=[]
    before,after=r.get('flat_feedback_before'),r.get('flat_feedback_after')
    if before is not None and after is not None and (not summary or before!=after):
        value=f'{before:.2%} → {after:.2%}' if before!=after else f'{after:.2%}'
        parts.append(tr('不透明度 {0}',value))
    reason=FEEDBACK_REASONS.get(r.get('flat_feedback_reason'))
    if r.get('flat_feedback_reason')=='weak' and before is not None and not .10<before<.90:
        parts.append(tr('超出不透明度范围'))
    elif reason:
        parts.append(tr(reason))
    if summary:
        return parts
    for metric,caption,fmt in (
            ('clip','亮度达到 255 的样本 {0} → {1}',','),
            ('error','绝对误差 {0} → {1} 灰度级','.2f')):
        a,b=(r.get(f'flat_feedback_{metric}_{suffix}') for suffix in ('before','after'))
        if a is not None and b is not None:
            parts.append(tr(caption,format(a,fmt),format(b,fmt)))
    for key,caption in (('windows','局部窗口 {0}'),('candidates','候选数 {0}'),('ink','不可靠样本 {0}')):
        n=r.get('flat_feedback_'+key)
        if n is not None:
            parts.append(tr(caption,f'{n:,}'))
    if r.get('flat_feedback_peers') is not None:
        parts.append(word('refs',r['flat_feedback_peers']))
    if r.get('flat_feedback_sides'):
        parts.append(tr('参考边序号 {0}',', '.join(str(i+1) for i in r['flat_feedback_sides'])))
    if r.get('flat_feedback_spread') is not None:
        parts.append(tr('中位绝对偏差 {0} 个百分点',f"{100*r['flat_feedback_spread']:.2f}"))
    return parts


TRANSMISSION_MODES={
    'curve':'本边曲线', 'local':'局部证据', 'peer':'参考其他边',
    'keep':'保持原样', 'masked':'遮罩限制', 'insufficient':'证据不足',
}

FIT_KINDS={
    'normal':'常规过渡', 'dark':'额外加深', 'ring':'明暗振铃', 'unknown':'类型未定',
}


def _fit_details(fit):
    if not fit:
        return tr('无拟合记录')
    kind=tr(FIT_KINDS.get(fit['kind'],FIT_KINDS['unknown']))
    source=tr('参考同框其他边') if fit['shared'] else tr('仅本边')
    # The fitted model can be recorded without contributing to the initial pass.
    writes=tr('拟合写入 {0} px',f"{fit['pixels']:,}") if fit['pixels'] else tr('拟合未写入')
    return ' · '.join((tr('拟合 {0} · 可信度 {1}',kind,f"{fit['confidence']:.0%}"),source,writes,
                       tr('宽 {0} px · 不透明度 {1} 个百分点',f"{fit['width']:.2f}",f"{fit['extra']*100:+.2f}"),
                       tr('模糊 σ {0} px · 偏移 {1} px',f"{fit['sigma']:.2f}",f"{fit['offset']:+.2f}")))


def _brightness_stats(layer):
    up=int((layer.after>layer.before).sum())
    return tr('提亮 {0} px · 压暗 {1} px',up,layer.count-up)


def _optics_windows(r):
    return tr('透过率拟合通过 {0}/{1} 个窗口',
              f"{r['flat_optics_accepted']:,}",f"{r['flat_optics_checked']:,}")


def _contour_counts(r):
    if r.get('flat_compact_checked'):
        yield tr('轮廓修正采用 {0}/{1} 条边',r.get('flat_compact_accepted',0),
                 r['flat_compact_checked'])
    # Short contours can be assessed together, without local windows.
    if 'flat_compact_windows' in r and 'flat_compact_hits' in r:
        yield tr('采用局部窗口 {0}/{1}',f"{r['flat_compact_hits']:,}",
                 f"{r['flat_compact_windows']:,}")


CONTOUR_REASONS={
    'independent':'单边证据充分',
    'mixed':'单边和其他轮廓证据共同修正',
    'supported':'其他边或明暗配对佐证',
    'compact':'通过小框检查',
    'short':'可用样本不足',
    'contrast':'缺少可靠底色',
    'clean':'未发现连续暗边',
    'ambiguous':'疑似笔画或证据不足',
    'protected':'本步保护线稿',
    'handled':'已修正或无可写像素',
    'opacity':'超出不透明度范围',
}


CONTINUITY_REASONS={
    **CONTOUR_REASONS,
    'adapted':'通过双向底色验证',
    'outside':'以框外底色为主',
    'inside':'以框内底色为主',
    'tiered':'分段采用不同的底色参考',
    'clean':'未发现明显亮暗偏差',
}
CONTOUR_STEPS={
    'flat_compact':('flat_contour_sides',CONTOUR_REASONS),
    'flat_continuity':('flat_continuity_sides',CONTINUITY_REASONS),
    'flat_guided':('flat_guided_sides',CONTINUITY_REASONS),
}


def contour_rows(facts,name='flat_compact'):
    """Use the solver's side IDs and original page coordinates, even on rotated boxes."""
    key,reasons=CONTOUR_STEPS[name]
    for side in facts.get(key,()):
        pixels=side['pixels']
        parts=[f'{pixels:,} px' if pixels else tr('本步跳过'),
               tr(reasons.get(side['reason'],'未记录原因'))]
        confidence=side.get('confidence')
        if confidence is not None:
            parts.append(tr('置信度 {0}',f'{confidence:.0%}'))
        start,end=(f'({x:.1f}, {y:.1f})' for x,y in (side['a'],side['b']))
        line=f"#{side['side']+1}   "+' · '.join(parts)+f'   {start} → {end}'
        yield side,line


def _with_sides(t,name,stats):
    lines=[line for _,line in contour_rows(t.facts,name)]
    if not lines:
        return stats
    return '\n'.join([stats,tr('逐边结果 · 仅统计本步合成前写入'),*lines])


def _correction_stats(t,name,state,stats,word):
    if state=='off':
        return stats
    r=t.report
    counts=[stats]
    kept=t.count(name)
    if kept:
        counts.append(_brightness_stats(t.layers[name]))
    if name=='flat_guided' and 'flat_guided_checked' in r:
        counts.append(tr('采用局部窗口 {0}/{1}',f"{r.get('flat_guided_accepted',0):,}",
                         f"{r['flat_guided_checked']:,}"))
        if 'flat_guided_relaxed' in r:
            counts.append(tr('其中放宽底色偏差上限后采用 {0} 个窗口',f"{r['flat_guided_relaxed']:,}"))
        if r.get('flat_guided_adaptive'):
            counts.append(tr('小框自适应采样 {0} 个窗口',f"{r['flat_guided_adaptive']:,}"))
        if r.get('flat_guided_tips'):
            counts.append(tr('角点延伸 {0} px',f"{r['flat_guided_tips']:,}"))
        if r.get('flat_guided_aligned'):
            counts.append(tr('对边确认后修正 {0} px',f"{r['flat_guided_aligned']:,}"))
        if r.get('flat_guided_cross'):
            counts.append(tr('窄框逐行修正 {0} px',f"{r['flat_guided_cross']:,}"))
        if r.get('flat_guided_paper'):
            counts.append(tr('浅底窄边修正 {0} px',f"{r['flat_guided_paper']:,}"))
        if r.get('flat_guided_halo'):
            counts.append(tr('小框亮暗边修正 {0} px',f"{r['flat_guided_halo']:,}"))
    if name=='flat_continuity' and 'flat_continuity_checked' in r:
        counts.append(tr('检查 {0} px · 仅复核已修正像素 {1} px',
                         f"{r['flat_continuity_checked']:,}",f"{r.get('flat_continuity_reviewed',0):,}"))
    pixels=r.get(name+'_pixels',0)
    if pixels>kept:
        counts.extend((tr('以下为合成前统计'),word('applied',f'{pixels:,}')))
        if name+'_up' in r and name+'_down' in r:
            counts.append(tr('提亮 {0} px · 压暗 {1} px',r[name+'_up'],r[name+'_down']))
    if r.get(name+'_sides'):
        counts.append(tr('修正边序号 {0}',', '.join(str(i+1) for i in r[name+'_sides'])))
    text=' · '.join(counts)
    tiers=('flat_continuity_dual','flat_continuity_outer','flat_continuity_inner')
    if name=='flat_continuity' and all(k in r for k in tiers):
        text+='\n'+tr('合成前写入 · 双侧 {0} px · 框外为主 {1} px · 框内为主 {2} px',
                       *(f'{r[k]:,}' for k in tiers))
    return text


def _compact_stats(t,state,stats,word):
    if state=='off':
        return stats
    r=t.report
    counts=[stats]
    pixels=r.get('flat_compact_pixels',0)
    kept=t.count('flat_compact')
    if kept:
        counts.append(_brightness_stats(t.layers['flat_compact']))
    if pixels>kept:
        counts.extend((tr('以下为合成前统计'),word('applied',f'{pixels:,}')))
    counts.extend(_contour_counts(r))
    if 'flat_compact_guarded' in r:
        counts.append(tr('避开线稿 {0} px',f"{r['flat_compact_guarded']:,}"))
    if not (pixels or kept or t.facts.get("flat_contour_sides")):
        if not r.get('flat_compact_checked'):
            counts.append(tr('没有可供检查的轮廓边缘。'))
        elif not r.get('flat_compact_accepted'):
            counts.append(tr('未确认沿边连续的暗线。'))
        else:
            counts.append(tr('已确认暗边，保护线稿后没有可见改动。'))
    text=' · '.join(counts)
    fit=('flat_fit_checked','flat_fit_relaxed','flat_fit_accepted')
    if all(k in r for k in fit):
        text+='\n'+tr('底色拟合 · 已测误差 {0} 个窗口 · 放宽上限后通过 {1} 个 · 其中 {2} 个产生修正候选',
                       *(f'{r[k]:,}' for k in fit))
    return text


def _optics_stats(t,name,state,stats,word):
    r=t.report
    counts=[stats]
    if state=='off':
        return stats
    if name=='flat_optics':
        accepted=r.get('flat_optics_accepted',0)
        if 'flat_optics_checked' in r:
            counts.append(_optics_windows(r))
    else:
        if t.count(name):
            counts.append(_brightness_stats(t.layers[name]))
        # The decision totals cover the full box, while the layer only
        # contains rounded writes retained after overlap arbitration.
        accepted=r.get('flat_resolve_pixels',0)
        if accepted>t.count(name):
            counts.append(tr('以下为合成前统计'))
            counts.append(word('applied',f"{accepted:,}"))
        if accepted and 'flat_resolve_ink' in r:
            counts.append(tr('其中线稿 {0} px',f"{r['flat_resolve_ink']:,}"))
        if r.get('flat_resolve_rejected'):
            counts.append(tr('未采纳 {0} px',f"{r['flat_resolve_rejected']:,}"))
    # The first skipped tile cannot explain a successful fit in another tile.
    if not accepted and name in t.reasons:
        counts.append(word(t.reasons[name]))
    return ' · '.join(counts)


def _side_stats(t,name,stats):
    r=t.report
    edges=r[name+'_edges']
    changed=sum(edge['pixels']>0 for edge in edges)
    total=len(edges)
    counts=[stats]
    # The visible layer excludes pixels owned by another box. Only the
    # pre-composite report can attribute individual pixels to specific sides.
    layer=t.layers.get(name)
    if layer is not None and layer.count:
        counts.append(_brightness_stats(layer))
    if r.get(name+'_pixels',0)>t.count(name):
        counts.append(tr('以下为合成前统计'))
    counts.append(tr('已检查 {0}/{1} 条边 · 改动 {2} 条 · 保持 {3} 条',
                     r.get(name+'_checked',total),total,changed,total-changed))
    rows=[]
    for edge in edges:
        label=tr(TRANSMISSION_MODES[edge['mode']])
        row=f"#{edge['index']+1} {label} {edge['confidence']:.0%}"
        if edge['pixels']:
            row+=f" ({edge['pixels']:,} px)"
        rows.append(row)
    lines=[' · '.join(counts),tr('逐边置信度')+'   '+' · '.join(rows)]
    if name=='transmission' and any(edge.get('fit') for edge in edges):
        lines.extend(f"#{edge['index']+1} {_fit_details(edge.get('fit'))}" for edge in edges)
    return '\n'.join(lines)


def _edge_stats(t,name,stats):
    # Use the inspector layer for writes. It excludes pixels claimed by
    # another box, unlike the number of samples checked during the fit.
    r=t.report
    counts=[stats]
    checked=r.get(name+'_checked',0)
    if name in ('transmission','side_response'):
        if r.get(name+'_edges'):
            return _side_stats(t,name,stats)
        # Sides and accepted profiles have different units.
        if name+'_checked' in r:
            counts.append(tr('已检查 {0} 条边',checked))
        if name=='transmission' and 'transmission_windows' in r:
            counts.append(tr('采纳 {0} 组透过率曲线',r['transmission_windows']))
            if checked and not r['transmission_windows'] and not r.get('transmission_pixels'):
                counts.append(tr('未确认可靠的外亮内暗偏差'))
    elif checked:
        counts.append(tr('采用 {0}/{1} 段',r.get(name+'_windows',0),checked))
    if name=='flat_strokes' and 'flat_strokes_hard' in r and 'flat_strokes_soft' in r:
        counts.append(tr('本步保护 {0} px · 允许微调 {1} px',
                         f"{r['flat_strokes_hard']:,}",f"{r['flat_strokes_soft']:,}"))
    layer=t.layers.get(name)
    if layer is not None and layer.count:
        counts.append(_brightness_stats(layer))
        if r.get(name+'_sides') and (name not in ('rim_local','transmission','side_response') or layer.count==r.get(name+'_pixels')):
            counts.append(tr('修正边序号 {0}',', '.join(str(i+1) for i in r[name+'_sides'])))
    elif name=='flat_seam' and checked and not r.get('flat_seam_windows'):
        counts.append(tr('未确认连续的细窄残留。'))
    return ' · '.join(counts)


def _rim_local_stats(t,state,stats):
    if state=='off':
        return stats
    f=t.facts
    counts=[stats]
    if f.get('rim_local_independent'):
        counts.append(tr('无主网格，独立检测边缘'))
    if 'rim_local_candidates' in f:
        counts.append(tr('候选网格 {0} 个',f['rim_local_candidates']))
    period=f.get('rim_local_period')
    if period and period>0:
        counts.append(tr('框外周期 {0} px',f'{period:.3f}'))
    elif 'rim_local_candidates' in f:
        counts.append(tr('无可用边缘网格'))
        return ' · '.join(counts)
    if 'rim_local_checked' in f:
        counts.append(tr('已检查 {0} 条边',f['rim_local_checked']))
    if 'rim_local_accepted' in f:
        counts.append(tr('通过复核 {0} 段',f['rim_local_accepted']))
        if not f['rim_local_accepted'] and not t.report.get('rim_local_pixels'):
            counts.append(tr('未确认可靠残留'))
    if f.get('rim_local_recheck'):
        recheck=f"{f['rim_local_recheck']:,}"
        if t.report.get('rim_local_pixels',0)>t.count('rim_local'):
            counts.append(tr('合成前二次修正 {0} px',recheck))
        else:
            counts.append(tr('二次修正 {0} px',recheck))
    return _edge_stats(t,'rim_local',' · '.join(counts))


def _skip_reason(t,name,word):
    """Only use gates that the actual solver evaluates before recording a step."""
    a=t.report.get('opacity_used')
    if a is None:return
    if name=='flat_feedback' and (t.facts.get('manual') or t.report.get('flat_meter_reason')=='manual'):
        return word('manual')
    if name in ('flat_meter','flat_feedback') and t.facts.get('tiled'):return word('oversize')
    if a==0:return note('zero')
    if name in ('flat_meter','flat_feedback'):return
    if name=='border' and not .12<a<.85:return note('border_limit',f'{a:.2%}')
    if name=='rim_local' and (t.facts.get('fits',0)>1 or len(t.report.get('phase_grids',()))>1):
        return word('multi')
    if name=='flat_local' and 'flat_review' in t.history:return note('no_retry')
    if name.startswith('flat_') and a>=.95:
        return note('flat_limit',f'{a:.2%}')
    if name.startswith('flat_') and 'flat_lines' not in t.history and 0<a<.95:
        return note('no_flat')
    if name in CONTOUR_STEPS:
        if not .1<a<.9:
            return tr('不透明度为 {0}，轮廓修正要求高于 10% 且低于 90%。',f'{a:.2%}')
        return tr('没有可供检查的轮廓边缘。')
    if name in ('transmission','border','side_response','rim_local') and t.facts.get('tiled'):
        return word('oversize')


def _quality_stats(report):
    if 'flat_candidates_pixels' not in report:
        return []
    return [tr('合成前有候选 {0} px · 多个候选 {1} px · 采纳 {2} px · 保留反算 {3} px',
               *(f"{report.get('flat_'+key+'_pixels',0):,}"
                 for key in ('candidates','competing','chosen','rejected')))]


def describe(t,name,state,word):
    r=t.report
    stats=word('applied',f'{t.count(name):,}') if state=='changed' else word(state)
    if state=='off' and (name in LABELS or name in ('rim','paper')):
        reason=_skip_reason(t,name,word)
        if reason:stats+=' · '+reason
    if t.flat and name=='metering':
        counts=[word('stage_count',len(t.ran[name]),len(FLAT[name])),
                word('sample_count',t.facts.get('samples',0))]
        if 'flat_meter_after' in r:
            counts.extend(_meter_stats(r,word))
        else:
            counts.append(tr('不透明度 {0}',f"{r['opacity_used']:.2%}"))
        if 'flat_feedback' in t.ran[name] and r.get('flat_feedback_reason')!='clean':
            counts.extend((word('flat_feedback'),*_feedback_stats(r,word,summary=True)))
        return (word('g_meter'),tr('先复核本框测光和同页参考，再检查高光溢出和边缘残留。手动设置优先。'),
                ' · '.join(counts))
    if name=='flat_meter':
        return (tr('手动值直接保留。自动测光时检查初值是否需要校准。'),
                tr('比较本框多段读数，有可靠的同页参考时再交叉验证。仅在证据一致时调整，像素变化见反算步骤。'),
                ' · '.join([stats,*_meter_stats(r,word)]))
    if name=='flat_feedback':
        return (tr('平涂框使用自动不透明度且初值高于 10%、低于 90%。至少需要两条边上的三个可靠窗口。'),
                tr('比较候选不透明度下的高光溢出和边缘误差。仅在多项证据一致时调整不透明度，像素变化见反算步骤。'),
                stats if state=='off' else ' · '.join([stats,*_feedback_stats(r,word)]))
    if t.flat and name in FLAT:
        counts=[stats,word('stage_count',len(t.ran[name]),len(FLAT[name]))]
        counts.extend(f'{word(key)} {t.count(key):,} px' for key in t.ran[name] if t.count(key))
        if not t.count(name) and any(t.count(key) for key in t.ran[name]):
            counts.append(word('net_zero'))
        if name=='flat_analysis':
            if 'flat_optics' in t.ran[name] and 'flat_optics_checked' in r:
                counts.append(_optics_windows(r))
            if 'flat_lines_pixels' in r:
                counts.append(tr('保护范围 {0} px',f"{r['flat_lines_pixels']:,}"))
            if 'flat_strokes_hard' in r:
                counts.append(tr('线条穿过边界')+f" {r['flat_strokes_hard']:,} px")
            return (tr('检查框内和穿过边界的笔画。'),
                    tr('分析局部底色、线条和边缘透过率，供各方案共用。此处仅记录分析结果。'),
                    ' · '.join(counts))
        if name=='base':
            return (word('g_base'),
                    tr('按覆盖率反算亮度。核对局部和多条边的透过率，参考其他方向的边验证原始轮廓。'),
                    ' · '.join(counts))
        if name=='rim':
            if 'flat_compact' in t.ran[name]:
                counts.extend(_contour_counts(r))
            if t.facts.get('flat_contour_sides'):
                counts.append(tr('在「自适应轮廓边缘修正」中查看逐边结果。'))
            if t.facts.get('flat_continuity_sides'):
                counts.append(tr('在「自适应边缘连续性修正」中查看逐边结果。'))
            if t.facts.get('flat_guided_sides'):
                counts.append(tr('在「单侧引导双向修正」中查看逐边结果。'))
            if r.get('flat_short_sides'):
                counts.append(tr('自适应短边采样 · 边序号 {0}',', '.join(str(i+1) for i in r['flat_short_sides'])))
            return (tr('沿真实轮廓分段检查边缘透过率。'),
                    tr('对照轮廓内外的底色，比较各方案对暗边、亮晕和穿边笔画的修正。每个像素只计入获选方案。'),
                    ' · '.join(counts))
        if name=='flat_fill':
            return (tr('检查平滑区域的噪声和明暗梯度。'),
                    tr('比较渐变、局部降噪和连通白底的修正方案，保留真实的浅灰和线条。'),
                    ' · '.join(counts))
        counts.extend(_quality_stats(r))
        return (word('g_end'),
                tr('先逐像素复核候选，再按重叠归属合成并校准色度。获选改动归入来源步骤，完整结果见“最终变化”。'),
                ' · '.join(counts))
    if name=='flat_quality':
        return (tr('逐像素检查各方案给出的亮度。'),
                tr('依据两侧底色和线稿保护择优。证据不足时保留反算。点击画面，在像素记录中查看候选和取舍原因。'),
                ' · '.join([stats,*_quality_stats(r)]))
    if name=='transmission':
        return (tr('逐边检查实际轮廓两侧的样本，评估每条边的透过率曲线。'),
                tr('拟合类型描述亮度变化。必要时参考同框其他边，保护线稿。拟合写入只计该拟合实际改动的像素。'),
                stats if state=='off' else _edge_stats(t,name,stats))
    if name=='side_response':
        return (tr('其他边缘修正结束后，逐边复核仍然存在的亮暗偏差。'),
                tr('结合本边、同框其他边、局部亮度和网格证据，按置信度修正残留。保护线稿，证据不足时保持原样。'),
                stats if state=='off' else _edge_stats(t,name,stats))
    if name=='border':
        if r.get('border_sides'):
            why=tr('修正边序号 {0}',', '.join(str(i+1) for i in r['border_sides']))
        elif r.get('border_checked'):
            why=tr('没有可靠的边缘加深证据。')
        else:
            why=tr('没有足够的跨边样本，沿用基础反算。')
        return (tr('沿真实轮廓分段检查边缘透过率。'),
                tr('仅补偿证据充分的局部加深，保留笔画和正常柔边。'),
                stats if state=='off' else ' · '.join((stats,tr('采用 {0}/{1} 段',r.get('border_windows',0),r.get('border_checked',0)),why)))
    if name=='rim_local':
        return (tr('沿矩形或编辑后的多边形内框独立验证边缘网格，框内信噪比不限制这一步。'),
                tr('逐段检查成对亮暗带或单侧衰减。复测已调整区域，只修正剩余偏差，保护线稿。'),
                _rim_local_stats(t,state,stats))
    if name=='flat_lines':
        if 'flat_lines_pixels' in r:
            stats+=' · '+tr('保护范围 {0} px',f"{r['flat_lines_pixels']:,}")
        return (tr('检查框内和穿过边界的笔画。'),
                tr('先标记疑似笔画，暂时跳过这些像素。边缘复检后再分级处理。'),stats)
    if name=='flat_optics':
        return (tr('8% < 不透明度 < 93% 时，沿实际轮廓寻找框内外底色平滑的区段。'),
                tr('从两侧亮度估计局部边界位置和模糊宽度，也检查反复出现的亮暗带。只记录可靠的透过率估计，供最后复核使用。'),
                _optics_stats(t,name,state,stats,word))
    if name=='flat_profile':
        return (tr('边界两侧有可靠的亮度样本。'),
                tr('分段估计边界位置和模糊宽度，微调像素覆盖率，避开线稿和已修正的深边。'),
                _edge_stats(t,name,stats))
    if name in ('flat_transfer','flat_nominal','flat_balance'):
        if state!='off':
            stats=_edge_stats(t,name,stats)
            if name+'_pixels' in r:
                stats+=' · '+tr('合成前采纳 {0} px',f"{r[name+'_pixels']:,}")
        if name=='flat_balance':
            return (tr('框内外各自都有稳定底色，且多个方案的修正方向一致。'),
                    tr('对照两侧底色复核残余偏差，限制提亮或压暗幅度。跳过线稿、真实明暗台阶和只有单侧证据的位置。'),stats)
        if name=='flat_transfer':
            return (tr('多条边的明暗偏差支持同一种透过率变化。'),
                    tr('综合各边亮度估计透过率，用原始像素重新反算，再与其他方案比较。'),stats)
        return (tr('其他方向的边可以证实原始轮廓的覆盖率。'),
                tr('按原始轮廓核对反算结果，保留与边缘平行的真实亮暗细线。'),stats)
    if name=='flat_seam':
        if r.get('flat_short_sides'):
            stats+=' · '+tr('自适应短边采样 · 边序号 {0}',', '.join(str(i+1) for i in r['flat_short_sides']))
            return (tr('短边常规样本不足，检查内外两侧是否有连续的亮暗带。'),
                    tr('按边长调整端点留白，借用邻近底色估计亮度。只修正本边残留，避开受保护的线稿。'),
                    _edge_stats(t,name,stats))
        return (tr('对比边界两侧的亮度趋势，检查明暗偏差是否沿边连续。'),
                tr('提亮内侧暗线，压暗外侧亮晕。跳过已修正的深边、明显笔画和证据不足的区域。'),
                _edge_stats(t,name,stats))
    if name=='flat_compact':
        stats=_compact_stats(t,state,stats,word)
        return (tr('10% < 不透明度 < 90% 时，沿平涂框的实际轮廓比较内外底色。'),
                tr('按局部底色变化调整拟合误差上限。通过拟合后仍须确认沿边的暗线，避开穿边笔画。'),
                _with_sides(t,name,stats))
    if name in ('flat_continuity','flat_guided'):
        stats=_correction_stats(t,name,state,stats,word)
        if name=='flat_guided':
            if t.report.get('flat_guided_cross'):
                return (tr('两条长边在不同底色上反复出现相似的亮边和暗边。'),
                        tr('沿同一行或列检查边界两侧，保留穿过边界的笔画。平滑处参考框外底色，排线间隙按局部亮度修正。计数重叠时只采用一次修正。'),
                        _with_sides(t,name,stats))
            if t.report.get('flat_guided_halo'):
                return (tr('小框边缘连续出现反算过亮的像素，附近有稳定的框外底色。'),
                        tr('独立复核小框边界，不要求常规窗口拟合通过。压回亮边，确认内侧回到底色后再提亮暗边，避开笔画。'),
                        _with_sides(t,name,stats))
            return (tr('平涂框不透明度在 10% 与 90% 之间。检查框外稳定底色或两条相对长边重复出现的亮暗残留。'),
                    tr('按实测过渡宽度查找残留。小框沿边复核角点，接近水平或竖直的长窄框可由对边确认，再按当前行或列校正。保留笔画和真实的明暗分界。'),
                    _with_sides(t,name,stats))
        return (tr('仅平涂且 10% < 不透明度 < 90% 时，沿实际内框边界对照内外底色。'),
                tr('优先参考框内外两侧。只有一侧可靠时，用该侧底色小幅修正亮暗偏差。两侧都不可靠时跳过，避开笔画和已修正像素。'),
                _with_sides(t,name,stats))
    if name=='flat_gradient':
        if 'flat_gradient_samples' in r:
            stats+=' · '+word('sample_count',f"{r['flat_gradient_samples']:,}")
        if 'flat_gradient_wide_samples' in r:
            stats+=' · '+tr('其中通过双侧验证的宽条带 {0} 条',f"{r['flat_gradient_wide_samples']:,}")
        return (tr('对比框内外的局部底色，检查渐变是否连续。'),
                tr('用较宽的条带从两侧复核轻微偏差。只校准缓慢变化的底色，保留笔画、高光和明暗分界。'),stats)
    if name=='flat_smooth':
        if 'flat_noise' in r:
            outside=r.get('flat_noise_outside')
            stats+=' · '+tr('噪声估计（框内 / 框外）{0} / {1}',r['flat_noise'],
                             outside if outside is not None else '–')
        if 'flat_noise_local_pixels' in r:
            stats+=' · '+tr('噪声明显偏离整框估计的内部样本 {0} px',f"{r['flat_noise_local_pixels']:,}")
        return (tr('检查平滑区域的噪声和明暗梯度。'),
                tr('对比框内外局部噪声，按区域抑制反算放大的噪声，保留自然渐变。'),stats)
    if name=='flat_paper':
        if state!='off':
            stats+=' · '+tr('白底参考 {0}',r.get('flat_white') or '–')
            if 'flat_paper_guard_pixels' in r:
                stats+=' · '+tr('保留浅灰 {0} px',f"{r['flat_paper_guard_pixels']:,}")
        return (tr('框外有可靠白底，且与当前区域相连。'),
                tr('用最近的可靠框外纸色校准相连的亮区，避免把邻近浅灰区域提成白色。'),stats)
    if name=='flat_review':
        return (tr('沿轮廓分段检查原图的亮暗带，再测量反算后仍存在的偏差。'),
                tr('参考两侧底色，分别修正亮边、暗边和中间过渡，保留线稿和真实色阶。'),
                _edge_stats(t,name,stats))
    if name=='flat_local':
        return (tr('常规窗口的底色拟合误差过大，改用更短的区段复检。'),
                tr('分别测量两侧底色。只在原图外亮内暗且沿边连续的位置小幅修正，跳过受保护的笔画和已修正像素。'),
                _edge_stats(t,name,stats))
    if name=='flat_resolve':
        return (tr('边缘复检后，检查局部透过率和穿过边界的笔画。'),
                tr('比较原始反算、已有修正和按可靠透过率重算的结果。只采用能改善边缘且保持线条连贯的调整。'),
                _optics_stats(t,name,state,stats,word))
    if name=='flat_corners':
        return (tr('相邻边已确认亮暗偏差，角点或短边的局部样本也支持修正。'),
                tr('参考相邻边估算补偿量，避开笔画和拐角处真实的明暗分界。'),
                _edge_stats(t,name,stats))
    if name=='flat_strokes':
        return (tr('复核初筛标记的疑似笔画，检查是否与沿边的亮暗带一致。'),
                tr('保留清晰笔画。仅当较弱的疑似笔画符合残留特征时，才小幅调整亮度。'),
                _edge_stats(t,name,stats))
    return None
