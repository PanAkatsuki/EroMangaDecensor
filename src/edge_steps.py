"""Localized rules for the bordered halftone inspector. The uniform catalogue stays independent."""
import numpy as np
import ui_locale
from edge_pipeline import GROUPS

# Each field is Chinese, English and Japanese. Keep the condition separate from the strategy.
RULES = {
    'edge_meter': (
        ("测光与轮廓拟合", "Exposure and profile", "測光と輪郭推定"),
        ("常规尺寸的有边缘框", "Regular bordered box", "通常サイズの縁付き枠"),
        ("估算透过率，逐边拟合偏移、倾斜和模糊宽度。", "Estimate transmission, offset, tilt and blur along each edge.", "透過率と各辺のずれ、傾き、ぼけ幅を推定します。"),
    ),
    'edge_grid': (
        ("网点与前景分析", "Screen and foreground", "網点と前景の解析"),
        ("黑白网点模式", "B&W halftone mode", "白黒の網点モード"),
        ("检查周期、局部纹理和前景保护范围。此处只分析。", "Measure the period, local texture and foreground protection without editing pixels.", "周期、局所模様、前景の保護範囲を調べます。画素は変更しません。"),
    ),
    'edge_base': (
        ("基础反算与分区", "Inversion and zones", "逆算と領域分割"),
        ("常规尺寸的有边缘框", "Regular bordered box", "通常サイズの縁付き枠"),
        ("先反算亮度。没有主网格时，可分区处理边缘、内部和笔画。", "Invert brightness first. Without a primary grid, process the rim, interior and strokes separately.", "明るさを逆算し、主網点がない場合は縁、内部、線を別々に処理します。"),
    ),
    'edge_recovery': (
        ("局部恢复与保护", "Local reconstruction", "局所復元と保護"),
        ("边缘拟合成功", "A valid edge profile", "輪郭の推定に成功"),
        ("融合局部预测，保留前景，再用边缘两侧的底色修正接缝。", "Blend local predictions, preserve foreground marks, then match the backing on both sides.", "局所予測を合成して前景を保護し、両側の地色で継ぎ目を補正します。"),
    ),
    'edge_detail': (
        ("细节与边缘净化", "Detail and cleanup", "細部と縁の補正"),
        ("根据恢复方法和强度逐项判断", "Depends on method and strength", "復元方法と強度で個別に判定"),
        ("检查线稿、灰边和重复暗带，最后应用强度设置。", "Check strokes, halos and repeated dark bands, then apply the selected strengths.", "線画、灰色の縁、繰り返す暗い帯を調べ、強度を適用します。"),
    ),
    'texture': (
        ("网点纹理恢复", "Halftone texture", "網点の復元"),
        ("主网格或局部拟合有效", "A primary grid or local fit", "主網点または局所推定が有効"),
        ("检查墨线、同相位权重和对比度。有边缘模式直接应用滤波。", "Inspect ink, phase weights and contrast. Bordered mode applies the filter in one pass.", "墨線、同位相の重み、コントラストを確認し、フィルターを一度適用します。"),
    ),
    'edge_finish': (
        ("白底与合成", "Paper and output", "白地と合成"),
        ("恢复结果进入页面合成", "The patch enters compositing", "復元結果をページに合成"),
        ("检查白底残留，按实际轮廓和重叠归属合成，再校准色度。", "Check white areas, respect the contour and overlap ownership, then calibrate chroma.", "白地を確認し、実際の輪郭と重なりを考慮して合成し、色度を調整します。"),
    ),
    'peer_meter': (
        ("同类框测光参考", "Exposure references", "同種枠の測光参照"),
        ("同类框有足够且接近的测光值", "Similar, well-sampled readings of this type", "同種の枠に近い測光値がある"),
        ("用加权中位数稳定估计，参考可包含本框。手动不透明度优先。", "Use a weighted median, which can include this box. Manual opacity takes priority.", "この枠を含めた加重中央値を使います。手動の不透明度を優先します。"),
    ),
    'edge_fit': (
        ("四边轮廓拟合", "Fit four edges", "四辺の輪郭推定"),
        ("启用分区与混合，非经典模式，自动测光或手动不透明度 ≥ 18%", "Zones and blending enabled, non-classic mode, automatic opacity or manual opacity ≥ 18%", "領域分割と合成が有効で従来方式以外、自動または手動不透明度が18%以上"),
        ("按上、右、下、左显示边界偏移和模糊宽度，单位为像素。", "Show offset and blur in pixels in top, right, bottom, left order.", "上、右、下、左の順にずれとぼけ幅をピクセルで表示します。"),
    ),
    'edge_release': (
        ("前景网点复核", "Foreground check", "前景の網点再検証"),
        ("边缘拟合成功且有主网格", "Valid profile and primary grid", "輪郭推定に成功し主網点がある"),
        ("检查被保护的亮点能否由网格解释。解除保护只改变后续资格。", "Release bright peaks consistent with the grid for later processing. This check changes eligibility only.", "網点に合う明るい点を後続処理の対象に戻します。ここでは保護の判定だけを変えます。"),
    ),
    'split_band': (
        ("边缘与内部分区", "Rim and interior", "縁と内部の分割"),
        ("分区开启且未确认主网格", "Zones enabled without a primary grid", "領域分割が有効で主網点が未確定"),
        ("分开估计边缘和内部亮度，避开前景。", "Estimate the rim and interior separately while protecting foreground marks.", "前景を保護しながら縁と内部の明るさを別々に推定します。"),
    ),
    'split_blend': (
        ("分区融合", "Blend zones", "領域の合成"),
        ("分区路径且混合强度大于零", "Zoned pass with positive blend strength", "領域分割を行い、合成強度が正"),
        ("结合分区结果和周围亮度修正过渡。", "Blend the zoned result with nearby tone estimates.", "領域ごとの結果を周囲の明るさに合わせます。"),
    ),
    'split_lines': (
        ("分区线稿校正", "Stroke adjustment", "領域内の線画補正"),
        ("分区细节可用且线稿强度大于零", "Zone details available and stroke strength positive", "細部が使え、線画強度が正"),
        ("检查穿过色块的笔画并修正断续。", "Check continuity of strokes crossing the block.", "枠を横切る線の連続性を補正します。"),
    ),
    'split_merge': (
        ("分区强度合成", "Blend strength", "領域の合成強度"),
        ("执行分区混合", "Zone blending ran", "領域の合成を実行"),
        ("按混合比例和有效范围合成基础结果。", "Apply the blend fraction and coverage to the base result.", "合成率と有効範囲を適用します。"),
    ),
    'edge_mix': (
        ("局部预测融合", "Local blend", "局所予測の合成"),
        ("边缘拟合成功", "A valid edge profile", "輪郭の推定に成功"),
        ("按边缘距离和结构强度将局部预测或平滑值与基础结果混合。", "Blend predicted or smoothed tones by distance and structure strength.", "縁までの距離と構造の強さで予測値または平滑値を合成します。"),
    ),
    'edge_protect': (
        ("前景保护", "Foreground guard", "前景保護"),
        ("边缘拟合成功", "A valid edge profile", "輪郭の推定に成功"),
        ("把可信前景恢复为输入值。高亮仅显示实际改变的像素。", "Restore reliable foreground marks to the input. Highlights show actual changes only.", "確かな前景を入力値に戻します。変化した画素だけを表示します。"),
    ),
    'edge_transition': (
        ("接缝修正", "Seam correction", "継ぎ目補正"),
        ("边缘拟合成功", "A valid edge profile", "輪郭の推定に成功"),
        ("比较内外底色，按连续性和线稿证据调整接缝亮度。", "Match the two sides where the backing is continuous and strokes are unlikely.", "内外の地色が続き、線画がない場所で明るさを合わせます。"),
    ),
    'detail_model': (
        ("细节模型", "Detail model", "細部モデル"),
        ("启用局部模型且混合强度大于零", "Local model enabled with positive blend strength", "局所モデルが有効で合成強度が正"),
        ("根据局部结构限制模型增量，保护墨线和密集网点。", "Limit model changes around ink and dense dots.", "墨線や密な網点付近ではモデルの補正量を抑えます。"),
    ),
    'detail_lines': (
        ("笔画连续性", "Stroke continuity", "線の連続性"),
        ("启用局部细节和线稿保护", "Local detail and line protection enabled", "局所細部と線画保護が有効"),
        ("沿四个方向检查暗色笔画的中断。", "Check four directions for breaks in dark strokes.", "暗い線の切れ目を四方向で調べます。"),
    ),
    'detail_signal': (
        ("原始纹理保留", "Signal retention", "原信号の保持"),
        ("可用内部样本至少 44 个", "At least 44 usable interior samples", "有効な内部標本が44個以上"),
        ("根据高光溢出比例判断内部信号的可靠度。", "Estimate signal reliability from the fraction of clipped highlights.", "ハイライトの飽和率から信号の信頼度を推定します。"),
    ),
    'edge_halo': (
        ("局部灰边修正", "Local halo", "局所の灰色縁"),
        ("已拟合并启用局部细节", "Valid profile and local detail enabled", "輪郭推定に成功し局所細部が有効"),
        ("比较模型处理前后的底色偏差，在平稳区域抑制灰边。", "Compare backing errors before and after detail prediction to reduce halos.", "細部予測の前後で地色の差を比べ、灰色の縁を抑えます。"),
    ),
    'edge_profile': (
        ("重复暗带修正", "Dark rim check", "暗い帯の補正"),
        ("多条边出现重复变暗的证据", "Several edges show consistent dark bands", "複数の辺に暗い帯がある"),
        ("逐边比较暗带的深度和覆盖长度，避免误修单根线条。", "Compare depth and extent across edges to protect isolated strokes.", "帯の深さと長さを辺ごとに確認し、単独の線を保護します。"),
    ),
    'edge_amount': (
        ("局部恢复强度", "Local strength", "局所復元強度"),
        ("拟合成功且混合强度低于 100%", "Valid profile and blend below 100%", "輪郭推定に成功し合成強度が100%未満"),
        ("按混合强度合并基础结果和局部恢复结果。", "Interpolate between the baseline and local result.", "基礎結果と局所復元結果を合成します。"),
    ),
    'split_amount': (
        ("分区强度", "Zone strength", "領域分割の強度"),
        ("网点回退且分区强度在 0% 和 100% 之间", "Flat fallback and zone strength between 0% and 100%", "平坦処理に戻り領域分割強度が0%より大きく100%未満"),
        ("按分区强度混入普通反算结果。", "Mix in the plain inverse at the selected zone strength.", "設定強度に応じて通常の逆算と合成します。"),
    ),
    'edge_clean': (
        ("边缘净化", "Edge cleanup", "縁の仕上げ"),
        ("网点回退、有效拟合且净化和混合强度大于零", "Flat fallback, valid profile, positive cleanup and blend strengths", "平坦処理で輪郭推定が有効、仕上げと合成の強度が正"),
        ("在可写的窄边缘内向底色收敛，避开笔画和受保护区域。", "Move only writable rim pixels toward the backing. Skip ink and protected areas.", "書き込める縁だけを地色に近づけ、線画や保護領域を除きます。"),
    ),
    'edge_shape': (
        ("内框轮廓合成", "Inner contour", "内枠の合成"),
        ("自定义内框或超大框", "Custom contour or oversized box", "カスタム内枠または特大枠"),
        ("合并实际内框的分块重算结果，外框限制写入。", "Combine tile corrections on the actual contour inside the outer boundary.", "実際の内枠で再計算したタイルを外枠内で合成します。"),
    ),
    'edge_extend': (
        ("外框扩展", "Outer extension", "外枠の拡張"),
        ("外框有符合条件的扩展部分", "Eligible outer extension", "外枠に拡張部分がある"),
        ("沿扩展轮廓补充覆盖，只记录本框最终获得的像素。", "Fill eligible extensions. Count only pixels won by this box.", "拡張輪郭を補い、この枠に属する画素だけを数えます。"),
    ),
}

NOTES = {
    'side_counts': ('距内框边 ≤ 3 px · 上 {0} / 右 {1} / 下 {2} / 左 {3}', 'Within 3 px · Top {0} / Right {1} / Bottom {2} / Left {3}', '内枠から3 px以内 · 上 {0} / 右 {1} / 下 {2} / 左 {3}'),
    'fit_used': ('已采用轮廓拟合结果', 'Using the fitted profile', '輪郭推定の結果を採用'),
    'no_trough': ('没有边通过暗带候选检查', 'No edge passed the dark band check', '暗い帯の候補となる辺なし'),
    'classic': ("经典模式不拟合轮廓", "Classic mode skips profile fitting", "従来方式では輪郭を推定しません"),
    'disabled': ("当前方法或强度未启用此步骤", "Disabled by method or strength", "現在の方式または強度では無効"),
    'low_alpha': ("手动不透明度低于 18%", "Manual opacity below 18%", "手動不透明度が18%未満"),
    'no_profile': ("没有可用的边缘拟合", "No valid edge profile", "有効な輪郭推定がありません"),
    'grid_route': ("主网格已确认，跳过回退分区", "Primary grid confirmed, fallback zones skipped", "主網点を確認し、代替の領域分割を省略"),
    'no_sample': ("可用样本不足", "Insufficient usable samples", "有効な標本が不足"),
    'no_zone': ("分区混合未运行或细节检查未通过", "Zone blending skipped or detail check failed", "領域合成を省略、または細部の判定が不成立"),
    'edge_none': ("没有符合条件的外框扩展", "No eligible outer extension", "拡張できる外枠がありません"),
    'no_adjust': ("当前强度无需二次混合", "No second blend at this strength", "現在の強度では再合成不要"),
    'unchanged': ("本框获得的像素取整后没有变化", "No rounded changes on owned pixels", "この枠の画素は丸め後に変化なし"),
    'profile_stats': ("轮廓样本 {0} · 置信度 {1}", "Profile samples {0} · Confidence {1}", "輪郭標本 {0} · 信頼度 {1}"),
    'offsets': ("偏移 / 模糊 {0}", "Offset / blur {0}", "ずれ / ぼけ {0}"),
    'released': ("解除保护候选 {0}", "Released candidates {0}", "保護解除候補 {0}"),
    'retained': ("保护候选 {0}", "Protected candidates {0}", "保護候補 {0}"),
    'edge_count': ("候选边 {0} · 通过 {1}", "Candidate edges {0} · Accepted {1}", "候補辺 {0} · 採用 {1}"),
    'knobs': ("分区 {0}% · 混合 {1}% · 净化 {2}%", "Zones {0}% · Blend {1}% · Cleanup {2}%", "分割 {0}% · 合成 {1}% · 仕上げ {2}%"),
    'insufficient_edges': ("多边证据不足", "Insufficient agreement across edges", "複数辺の一致が不足"),
    'flat_edge': ("未确认主网格，保留分区恢复", "No primary grid, zoned recovery remains available", "主網点未確定、領域別復元を継続"),
    'one_phase': ("有边缘模式一次写入同相位结果。权重不为零的像素取整后也可能不变。", "Bordered mode writes the phase result once. Nonzero weights can round to no change.", "同位相の結果を一度適用します。重みがあっても丸めで変化しない場合があります。"),
    'phase_gate': ("局部网格和同相位样本可用", "Local grid and phase samples available", "局所網点と同位相標本が有効"),
    'edge_phase': ("按网点周期和局部信噪比分配强度，权重图显示实际分配。", "Set weights from the period and local signal-to-noise ratio. The map shows the assigned weights.", "周期と局所信号対雑音比で重みを決め、重み図に表示します。"),
}


def localized(row,*args):
    return row[{'zh':0,'en':1,'ja':2}[ui_locale.LANG]].format(*args)


def label(key,*args):
    return localized(RULES[key][0] if key in RULES else NOTES[key],*args)


def handles(t,name):
    return name in RULES or name in ('phase_strength','adaptive','phase') or (
        name in ('small','narrow_meter') and t.facts.get('edge_profile_ok'))


def skipped(t,name):
    f=t.facts
    if name in t.reasons:return t.reasons[name]
    if f['tiled'] and name!='edge_extend':return 'oversize'
    if name=='peer_meter':return 'no_ref'
    if name=='edge_shape':return 'rect'
    if name=='edge_extend':return 'edge_none'
    if name in ('adaptive','phase','phase_strength'):return 'no_phase'
    if name.startswith('split_'):
        if f.get('has_grid'):return 'grid_route'
        if name=='split_amount':return 'no_adjust'
        if not f.get('edge_split') or name!='split_band' and not f.get('edge_blend'):return 'disabled'
        if name=='split_lines' and not f.get('edge_lines'):return 'disabled'
        if t.report['opacity_used']==0:return 'geometry'
        return 'no_zone'
    if not f.get('edge_profile_ok'):return t.reasons.get('edge_fit','no_profile')
    if name=='edge_release' and not f['has_grid']:return 'no_grid'
    if name=='edge_clean' and f['edge_step']:return 'grid_route'
    if name=='edge_amount':return 'no_adjust'
    if name=='detail_signal' and f['edge_detail'] and f['edge_mix']:return 'no_sample'
    if name in ('detail_model','detail_lines') and f['edge_detail'] and f['edge_mix']:
        if f['edge_neural' if name=='detail_model' else 'edge_use_lines']:return 'no_sample'
    return 'disabled'


def side_counts(t,name):
    """Assign each changed pixel to the nearest finite side, including corners once."""
    x,y,angle,w,h=t.facts['edge_rect']
    row,col=np.divmod(t.layers[name].indices,t.shape[1])
    dx,dy=col+t.left+.5-x,row+t.top+.5-y
    c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    u,v=dx*c+dy*s,dy*c-dx*s
    sides=np.stack((v,w-u,h-v,u))
    nearest=np.argmin(sides,axis=0)
    end_u,end_v=np.minimum(u,w-u),np.minimum(v,h-v)
    depth=np.minimum(end_u,end_v)
    close=depth**2+np.minimum(np.maximum(end_u,end_v),0.)**2<=9.
    return np.bincount(nearest[close],minlength=4)


def details(t,name,state,word):
    f,r=t.facts,t.report
    def note(key,*args):
        return label(key,*args) if key in NOTES else word(key,*args)
    if name in ('small','narrow_meter'):
        from halftone_steps import STEPS
        _,gate,method=STEPS[name]
        return ui_locale.tr(gate),ui_locale.tr(method),word('off')+' · '+note('fit_used')
    if name in ('phase_strength','adaptive','phase'):
        gate=note('phase_gate')
        how=note('edge_phase' if name=='phase_strength' else 'one_phase')
    else:
        _,gate,how=map(localized,RULES[name])
    items=[word('applied',f"{t.count(name):,}") if state=='changed' else word(state)]
    if name in GROUPS:
        ran=t.ran[name]
        items.append(word('stage_count',len(ran),len(GROUPS[name])))
        if not ran:items.append(word('selected_rule'))
        elif state=='still' and any(t.count(k) for k in ran):items.append(word('net_zero'))
        how+=' '+word('stage_effect')
    elif state=='off':
        reason=skipped(t,name)
        if reason=='geometry' and r['opacity_used']==0:
            from diagnostic_words import note as diagnostic_note
            items.append(diagnostic_note('zero'))
        else:
            items.append(note(reason))
    elif name in t.reasons:
        items.append(note(t.reasons[name]))
    elif state=='still':
        if name=='edge_profile' and not r.get('rim_profiles'):
            items.append(note('insufficient_edges' if f.get('edge_candidates') else 'no_trough'))
        elif name=='edge_clean' and (f['edge_trans']<.115 or f['edge_samples']<8 or f['edge_confidence']<.25):
            items.append(note('no_sample'))
        else:
            items.append(note('unchanged'))
    if (state=='changed' and 'edge_rect' in f and not f['custom'] and
            name in ('edge_transition','edge_clean','edge_halo','edge_profile','split_band','split_blend')):
        items.append(note('side_counts',*side_counts(t,name)))
    if name in ('edge_meter','peer_meter'):
        items.extend((word('sample_count',f['samples']),word('refs',f['near'])))
        if f['manual']:items.append(word('manual'))
    if name in ('edge_fit','edge_meter') and 'edge_offsets' in f:
        items.append(note('profile_stats',r['profile_count'],f"{r['profile_confidence']:.0%}"))
        if name=='edge_fit':
            items.append(note('offsets','  '.join(f'{v[0]:+.2f}/{v[2]:.2f}' for v in f['edge_offsets'])))
    if name in ('edge_grid','texture'):
        items.extend((word('period',f"{f['grid_period']:.3f}") if f['has_grid'] else
                      note('flat_edge') if not f['tiled'] and f.get('edge_split') else word('no_grid'),
                      word('fits',f.get('fits',0))))
    if name in ('edge_grid','edge_release') and 'foreground_released' in r:
        items.append(note('released',r['foreground_released']))
    if name in ('edge_protect','edge_recovery') and 'foreground_kept' in r:
        items.append(note('retained',r['foreground_kept']))
    if name in ('edge_detail','edge_profile') and 'edge_candidates' in f:
        items.append(note('edge_count',len(f['edge_candidates']),r.get('rim_profiles',0)))
    if name in ('texture','phase_strength','phase','adaptive') and 'phase_weighted' in f:
        items.extend((word('weighted',f"{f['phase_weighted']:,}"),word('phase_result',f"{t.count('phase'):,}")))
    if (name in ('edge_base','edge_detail','edge_amount','edge_clean') or name.startswith('split_')) and 'edge_strength' in f:
        items.append(note('knobs',f['edge_strength'],f['edge_mix'],f['edge_clean']))
    items.append(ui_locale.tr('不透明度 {0}',f"{r['opacity_used']:.2%}"))
    return gate,how,' · '.join(items)
