"""Color-only stage catalogue. Analysis steps never count as pixel edits."""
import ui_locale
from diagnostic_words import note

GROUPS = {
    'rgb_measure': ('rgb_palette','rgb_meter','rgb_gradient','rgb_coverage','rgb_grid','rgb_calibrate'),
    'rgb_decode': ('rgb_response','rgb_direct','rgb_tone','rgb_small'),
    'rgb_correct': ('rgb_local','rgb_chroma'),
    'rgb_edges': ('rgb_align','rgb_ink_edge','rgb_partial','rgb_join','rgb_screen','rgb_detail'),
}
OWNER = {key:group for group,keys in GROUPS.items() for key in keys}

# Each entry contains the label, condition and method in Chinese, English and Japanese.
RULES = {
    'rgb_measure': (
        ('测色与轮廓','Color and shape','色と輪郭'),
        ('整本或本框选择彩色。','Color is selected for the book or box.','ブックまたは枠がカラー設定です。'),
        ('分析纸色、墨色、透明度和实际轮廓，不修改像素。','Estimate paper, ink, opacity and boundary geometry without editing pixels.','紙色、インク、不透明度と輪郭を測定します。画素は変更しません。')),
    'rgb_decode': (
        ('彩色反算','Color recovery','カラー復元'),
        ('测光有效或手动指定了非零不透明度。','Valid samples or a positive manual opacity.','有効な測光値または手動の不透明度がある場合。'),
        ('根据颜色衰减选择一种反算方式。','Choose a decoding method based on color attenuation.','色の減衰に合わせて復元方法を選びます。')),
    'rgb_correct': (
        ('局部校色','Color correction','局所色補正'),
        ('已确认分通道响应或单色印刷曲线。','A channel response or single-ink curve is available.','色成分の応答または単色印刷の曲線が有効な場合。'),
        ('修正剩余色差，保留局部明暗变化。','Correct remaining color differences while retaining shading.','濃淡を保ちながら残った色ずれを補正します。')),
    'rgb_edges': (
        ('彩色边缘','Color edges','カラー境界'),
        ('直接反算有可靠渐变参照，或已采用分通道反算。','Direct recovery has validated gradients or channel recovery is active.','直接逆算で勾配が確認された場合、または色成分別に復元した場合。'),
        ('区分普通柔边和亮暗带，再按需保留网纹。','Distinguish soft edges from halos and retain screened detail where present.','通常のぼけと明暗の帯を区別し、必要に応じて網点を保ちます。')),
    'rgb_palette': (
        ('纸色与墨色','Paper and ink','紙色とインク'),
        ('读取彩色原图。','A color image is loaded.','カラー画像の読み込み時。'),
        ('用整页色相分布判断单色印刷或全彩。','Use the page hue distribution to distinguish single ink from full color.','ページ全体の色相分布から単色印刷かフルカラーかを判定します。')),
    'rgb_meter': (
        ('内外测光','Opacity samples','内外の測光'),
        ('选框大小有效且不透明度非零。','Valid box with nonzero opacity.','枠の大きさが有効で不透明度がゼロでない場合。'),
        ('按边分段配对内外样本。常规采样不足时检查小框，手动值优先。','Pair inner and outer strips. Try small-box samples if needed. Manual opacity takes priority.','各辺の内外を対にして測光し、不足時は小枠を調べます。手動値を優先します。')),
    'rgb_gradient': (
        ('渐变测色','Gradient samples','勾配測定'),
        ('常规测光有效，且可直接比较 RGB。','Standard samples support comparing RGB values.','通常の測光が有効で RGB 値を比較できる場合。'),
        ('将内外渐变外推到同一位置。交错分组验证透光率和墨色，误差更小时采用。','Project both gradients to the same position. Use the estimated transmission and tint only when they reduce error on held-out segments.','内外の勾配を同じ位置に外挿します。別の区間で誤差が減った場合のみ透過率と色を採用します。')),
    'rgb_align': (
        ('渐变边缘校准','Gradient edge fit','勾配による境界補正'),
        ('至少两条边支持同一颜色模型。','At least two sides support the same color model.','複数の辺で同じ色モデルが確認された場合。'),
        ('逐边复核位置和柔边宽度。只在独立样本误差降低时用原图重新反算。','Check position and blur per side. Decode from the source again only where independent samples confirm a better fit.','各辺の位置とぼけ幅を検証し、別のサンプルで改善が確認できた辺のみ原画像から再計算します。')),
    'rgb_ink_edge': (
        ('单色边缘校色','Local ink chroma','単色境界の色差補正'),
        ('单色印刷使用直接反算，且有常规测光样本。','Direct single-ink recovery with standard samples.','通常の測光値で単色印刷を直接逆算した場合。'),
        ('用独立的边缘样本确认色度模糊范围。只校正色差，保留亮度细节。','Verify chroma blur on independent edge samples. Correct only color differences and preserve luma detail.','別の境界サンプルで色差のぼけ幅を確認し、輝度の細部を維持して色差のみ補正します。')),
    'rgb_coverage': (
        ('覆盖率拟合','Mask coverage','被覆率の推定'),
        ('已确定不透明度。','Opacity is known.','不透明度が確定した場合。'),
        ('逐边拟合实际位置和模糊宽度。','Fit offset and blur on each edge.','各辺の位置ずれとぼけ幅を推定します。')),
    'rgb_grid': (
        ('彩色网纹检测','Screen detection','網点検出'),
        ('采样区短边至少 22 px，面积小于 45 万像素。','Patch at least 22 px across and under 450,000 pixels.','サンプルの短辺が 22 px 以上、面積が 45 万画素未満の場合。'),
        ('测量亮度周期。有网纹时仍独立校准颜色。','Measure luma periodicity independently of color calibration.','色補正とは独立に輝度の周期を調べます。')),
    'rgb_calibrate': (
        ('色差衰减测量','Channel response','色差の減衰'),
        ('常规全彩框有可用测光样本。','Full-color box with standard samples.','通常の測光が可能なフルカラー枠。'),
        ('检查亮度与色差的衰减是否一致。相同时沿用直接反算。','Compare luma and chroma loss. Use direct recovery for proportional loss.','輝度と色差の減衰が同じなら直接逆算します。')),
    'rgb_response': (
        ('分通道反算','Channel recovery','色成分別の復元'),
        ('估计不透明度至少 50%，亮度与色差的衰减明显不同。','Estimated opacity ≥ 50% with distinct luma and chroma loss.','推定不透明度が 50% 以上で輝度と色差の減衰が異なる場合。'),
        ('分别校准亮度、红色差和蓝色差，按覆盖率合成。','Calibrate luma, red and blue differences separately and blend by coverage.','輝度と赤・青の色差を個別に補正し、被覆率で合成します。')),
    'rgb_direct': (
        ('直接反算','Direct recovery','直接逆算'),
        ('未采用分通道或单色曲线反算。','No channel model or single-ink curve is used.','色成分別の復元や単色曲線を使わない場合。'),
        ('按墨色、覆盖率和透光率分别反算 RGB。','Recover RGB from ink, coverage and transmission.','インク色、被覆率と透過率から RGB を復元します。')),
    'rgb_tone': (
        ('单色亮度','Ink luminance','単色の輝度'),
        ('单色印刷且需要色度曲线。','Single ink needs a chroma curve.','単色印刷で色差曲線が必要な場合。'),
        ('以墨色为下限恢复亮度，避开网纹平滑。','Recover luma above the ink floor without smoothing the screen.','インクの輝度を下限として網点をぼかさずに復元します。')),
    'rgb_small': (
        ('小框亮度稳定','Small-box tone','小枠の輝度安定化'),
        ('单色反算且小框测光有效。','Single ink with valid small-box readings.','単色で小枠の測光が有効な場合。'),
        ('用小框的边缘样本限制亮度偏差。','Limit drift using the small box’s edge samples.','小枠の境界サンプルで輝度のずれを抑えます。')),
    'rgb_local': (
        ('局部色差校准','Local color match','局所色合わせ'),
        ('分通道反算后，至少 7 组配对样本中有 5 组互相支持。','After channel recovery, at least 5 of 7 or more sample pairs agree.','色成分別の復元後、7 組以上のうち少なくとも 5 組に整合性がある場合。'),
        ('只参考位置和原始颜色相近的样本，限制暗部补偿，排除孤立色差。','Use nearby samples of similar color, reject isolated shifts and limit corrections in shadows.','近くの似た色だけを参照し、孤立した色ずれを除外して暗部の補正を制限します。')),
    'rgb_chroma': (
        ('单色曲线回填','Ink color curve','単色の色差曲線'),
        ('单色亮度已恢复。','Single-ink luma has been restored.','単色の輝度を復元した後。'),
        ('用整页学习的亮度曲线恢复色度。','Recover chroma from the page’s luma curve.','ページで測定した輝度曲線から色差を復元します。')),
    'rgb_partial': (
        ('柔边覆盖率反算','Soft edge recovery','ぼけ境界の逆算'),
        ('未确认连续亮暗带。','No consistent halo was found.','連続した明暗の帯が確認されない場合。'),
        ('按边缘处的实际覆盖率校正部分遮盖的颜色。','Use partial coverage to recover edge colors.','境界で部分的に覆われた色を被覆率から復元します。')),
    'rgb_join': (
        ('边缘亮暗带衔接','Halo correction','明暗の帯の補正'),
        ('边界样本支持轻微亮暗带或双侧振铃。','Edge samples confirm mild halos or two-sided ringing.','境界で軽い明暗の帯または両側のリンギングが確認された場合。'),
        ('在窄带内连接内外颜色，用原图估计保留穿过边界的线条。','Join colors across a narrow band and retain crossing strokes using source detail.','狭い帯の内外をつなぎ、原画像から境界を横切る線を残します。')),
    'rgb_detail': (
        ('跨边细节恢复','Crossing detail','境界を横切る細部'),
        ('亮暗带衔接后，边界两侧均可取样，局部有可辨认的纹理或笔画。','After halo correction, both sides are accessible and local texture or strokes are visible.','境界補正後、両側からサンプルが得られ、模様や描線が確認できる場合。'),
        ('沿边界比较反算与衔接后的细节，只补回减弱的部分。平坦底色、转角和低透光区域受到保护。','Compare detail along the edge before and after blending. Restore lost contrast while protecting flat colors, corners and low-transmission areas.','境界に沿って補正前後の細部を比較し、平坦部、角、低透過部を保護しながら失われたコントラストを戻します。')),
    'rgb_screen': (
        ('边缘网纹保留','Screen detail','境界の網点保持'),
        ('边缘衔接且已测出周期网纹。','Halo correction with a measured screen.','境界補正で周期的な網点を検出した場合。'),
        ('按透光率补回原位置的亮度细节，不叠加色差。','Restore luma detail at its original position without adding chroma.','色差を加えず、透過率に応じて元の位置に輝度の細部を戻します。')),
}

NOTES = {
    'rgb_segments': ('验证通过 {0}/{1} 段','Validated {0}/{1} segments','検証済み {0}/{1} 区間'),
    'rgb_adopt': ('采用渐变测光','Gradient fit selected','勾配測定を採用'),
    'rgb_retained': ('保留原测光','Kept initial estimate','元の測光を維持'),
    'rgb_refined': ('重新校准 {0} 边','Refined {0} sides','{0} 辺を再補正'),
    'rgb_soft_ink': ('色度模糊 {0} px','Chroma blur {0} px','色差ぼけ {0} px'),
    'rgb_stages': ('彩色模块','Color stages','カラー処理'),
    'rgb_ref': ('可用参考 {0} 组','{0} reference pairs','参照 {0} 組'),
    'rgb_split': ('增益 Y / R−Y / B−Y  {0}','Gain Y / R−Y / B−Y  {0}','ゲイン Y / R−Y / B−Y  {0}'),
    'rgb_valid': ('局部参考 {0}/{1} 组','Local pairs {0}/{1}','局所参照 {0}/{1} 組'),
    'rgb_stable': ('未确认稳定的局部色差','No stable local shift','安定した局所色差なし'),
    'rgb_mild': ('轻微亮暗带','Mild halo','軽い明暗の帯'),
    'rgb_preserved': ('没有需补回的可靠细节','No reliable detail to restore','復元できる細部なし'),
    'rgb_strong': ('双侧振铃','Two-sided ringing','両側のリンギング'),
    'rgb_full': ('全彩','Full color','フルカラー'),
    'rgb_single': ('单色印刷','Single ink','単色印刷'),
    'rgb_other': ('当前使用其他分支','Different branch selected','別の経路を使用'),
    'rgb_missing': ('参考不足','Not enough samples','参照不足'),
    'rgb_big': ('选区过大','Oversized box','選択範囲が大きすぎます'),
    'rgb_zero': ('不透明度为零，保留原图','Zero opacity, unchanged','不透明度ゼロ、変更なし'),
    'rgb_no_fit': ('未确认分通道衰减','No distinct channel response','色成分ごとの減衰を確認できません'),
    'rgb_edge_count': ('轮廓拟合 {0} 边','Fitted {0} sides','{0} 辺を推定'),
}


def text(entry,*args):
    return entry[{'zh':0,'en':1,'ja':2}[ui_locale.LANG]].format(*args)


def label(key,*args):
    return text(RULES[key][0] if key in RULES else NOTES[key],*args)


def details(t,name,state,word):
    r,f=t.report,t.facts
    if name=='final':
        condition,method=word('finalwhen'),word('finalhow')
    else:
        _,gate,how=RULES[name]
        condition,method=text(gate),text(how)
    items=[word('applied',f"{t.count(name):,}") if state=='changed' else word(state)]
    decoder={'response':'rgb_response','ink_curve':'rgb_tone','direct':'rgb_direct'}.get(r.get('color_model'))
    if name in GROUPS:
        items.append(word('stage_count',len(t.ran[name]),len(GROUPS[name])))
    if r.get('color_skip'):
        items.append(label('rgb_big' if r['color_skip']=='large' else 'rgb_missing'))
    elif r['opacity_used']==0:
        items.append(label('rgb_zero'))
    elif name=='rgb_detail' and state=='still':
        items.append(label('rgb_preserved'))
    elif state=='off':
        if name=='rgb_local' and 'rgb_anchors' in f:
            items.append(label('rgb_stable'))
        elif name=='rgb_screen' and not r['period_px']:
            items.append(word('no_period'))
        elif name=='rgb_grid':
            items.append(word('geometry'))
        elif decoder and name in ('rgb_tone','rgb_direct','rgb_response','rgb_local','rgb_chroma','rgb_join','rgb_partial'):
            items.append(note('decoder',label(decoder)))
        else:
            items.append(label('rgb_other'))
    if decoder and name in ('rgb_decode','final'):
        items.append(note('decoder',label(decoder)))
    if name in ('rgb_measure','rgb_palette','final'):
        items.append(label('rgb_single' if f.get('toned') else 'rgb_full'))
    if name in ('rgb_measure','rgb_meter','final') and 'color_samples' in r:
        items.append(label('rgb_ref',r['color_samples']))
        if f.get('manual'):items.append(word('manual'))
    if name=='rgb_coverage' and r.get('color_fits'):
        items.append(label('rgb_edge_count',len(r['color_fits'])))
    if name in ('rgb_gradient','rgb_measure') and 'color_gradient_samples' in r:
        items.append(label('rgb_segments',r.get('color_gradient_valid',0),r['color_gradient_samples']))
        items.append(label('rgb_adopt' if r.get('color_gradient_fit') else 'rgb_retained'))
    if name in ('rgb_align','rgb_edges') and 'rgb_align' in t.history:
        items.append(label('rgb_refined',len(r.get('color_gradient_sides',()))))
    if name in ('rgb_ink_edge','rgb_edges') and 'color_chroma_sigma' in r:
        items.append(label('rgb_soft_ink',r['color_chroma_sigma']))
    if name in ('rgb_grid','rgb_screen','rgb_edges') and 'rgb_grid' in t.history:
        items.append(word('period',f"{r['period_px']:.3f}") if r['period_px'] else word('no_period'))
    if name in ('rgb_calibrate','rgb_response','rgb_decode') and 'rgb_calibrate' in t.history:
        if 'color_response_gains' in r:
            items.append(label('rgb_ref',r['color_response_samples']))
            items.append(label('rgb_split',' / '.join(f'{a:.2f}' for a in r['color_response_gains'])))
        else:
            items.append(label('rgb_no_fit'))
    if name in ('rgb_correct','rgb_local') and 'rgb_anchors' in f:
        items.append(label('rgb_valid',r.get('color_local_samples',0),f['rgb_anchors']))
    if name in ('rgb_join','rgb_edges') and 'rgb_join' in t.history:
        items.append(label('rgb_strong' if r.get('color_ringing') else 'rgb_mild'))
    return condition,method,' · '.join(items)
