"""Ordered step catalogue and diagnostic explanations for B&W uniform halftones."""
from ui_locale import tr
from diagnostic_words import note
from halftone_pipeline import GROUPS, OWNER, FALLBACK

from v2_steps import LABELS
TEXT = {
    **LABELS,
    'analysis_grid': '网点分析',
    'base': '反算与保护',
    'g_meter': '手动值优先。本框有测光样本或检测估计时独立测光。',
    'm_meter': '常规测光不足时检查小框、窄框或同页参考。仅显示提供初值的其他框。',
    'g_grid': '选择网点恢复。整框未确认时仍可检查局部。',
    'm_grid': '检测周期、方向和局部网格。同页参考只验证候选，像素取自本框附近。',
    'g_base': '框有可写区域，按实际轮廓处理。',
    'm_base': '按不透明度和覆盖率反算亮度，保护墨线和轮廓。',
    'g_tex': '发现可用的网格或通过独立的内外相位验证。',
    'm_tex': '按局部网格滤波并校准亮度和对比度。展开查看同相位强度和各分支。',
    'g_edge': '测量得到可用的边界样本，按每段的背景选择修正。',
    'm_edge': '共用边缘参照。窄框联合修正与局部暗边互斥，已补偿位置避免重复提亮。',
    'g_paper': '有连续白底或残留候选。无可靠网点时也检查白底。',
    'm_paper': '分别检查亮度、灰边和散点。竞争的候选只采用实际生效的补偿。',
    'g_end': '本框参与页面合成。',
    'm_end': '按重叠归属合成，参考原图校准色度。此处仅显示合成后的色度改动，完整结果见“最终变化”。',
    'peer_conflict': '同页参考值分歧过大',
    'stage_count': '运行 {0}/{1} 步',
    'stage_tip': '点击模块展开。计数为本模块的净变化，跨模块可能重叠。',
    'stage_effect': '按像素合计本模块各步的增减，排除其他模块的改动。',
    'phase_verified': '本框内外相位复核通过，内部独立校准',
    'phase_line': '基础 {0} ＋ 复核 {1} ＝ 综合 {2}',
    'diff_map': '差值图',
    'delta_tip': '颜色表示像素最大通道变化量',
    'timeline': '执行顺序',
    'stage_view': '七大模块',
    'net_zero': '各步骤的增减相互抵消',
    'selected_rule': '展开查看各步骤的判断依据',
    'core_short': '排除边缘后，内部样本不足一行',
    'coverage_short': '框内或框外有效样本不足 48 个',
    'coverage_stats': '有效样本（内/外）{0}/{1}',
    'offset_stats': '同相位采样方向 {0}',
    'phase_mask': '测量通过，保护或取整后没有净变化',
    'weights': '强度图',
    'weighted': '有权重 {0} px',
    'gap_stats': '局部复测通过 {0}/{1} 区 · 补滤 {2} 像素',
    'regular_limit': '整框补强未通过 · {0}',
    'phase_result': '实际变化 {0} px',
    'weight_line': '基础 {0} ＋ 规律性 {1} ＝ 综合 {2}',
    'phase_samples': '匹配样本（内/外）{0}/{1}',
    'phase_match': '相位一致度 {0}，要求 ≥ {1}',
    'phase_axes': '双向离散度（内/外）{0}',
    'limit_direction': '方向或周期支持不足',
    'limit_core': '内部样本不足或基础强度已饱和',
    'limit_stable': '稳定网点样本不足',
    'limit_samples': '内外亮度和振幅相近的样本不足',
    'limit_agreement': '内外相位一致度不足',
    'limit_pairs': '双向比对样本不足',
    'limit_balanced': '没有两个方向同时超出参考波动',
    'limit_split_weak': '框外两段参照未能分别验证相位',
    'phase_sparse': '少样本复核',
    'phase_pairs': '双向样本对 {0}/{1}',
    'phase_split': '分段最低一致度 {0}，要求 ≥ 96%',
    'phase_capped': '追加系数 {0}',
    'limit_local': '近邻参照未通过验证',
    'limit_skip': '规律性校准未执行',
    'phase_base': '仅用基础判断 · {0}',
    'final': '最终变化',
    'detect': '整框网点检测',
    'peer': '同页周期确认',
    'small': '小框亮度估计',
    'narrow_meter': '窄框联合测光',
    'inverse': '透明度反算',
    'calibrate': '初始边缘测量',
    'ink': '墨线保护',
    'local': '局部网点检测',
    'paired_check': '窄框候选检测',
    'phase_strength': '同相位强度评估',
    'phase': '同相位初次写入',
    'phase_commit': '同相位延迟写入',
    'adaptive': '自适应同相位滤波',
    'tone': '网点亮度校准',
    'contrast': '网点对比度',
    'secondary': '分区同相位',
    'compact_rim': '小框联合采样 · 修正 {0}/{1} 边 · {2} 像素',
    'balance_short': '边段过短或两侧有效样本不足',
    'compact_missing': '小框联合采样后仍缺少可靠的内外参照',
    'balance_rim': '双向边缘修正',
    'balance_tone': '局部底色参照',
    'balance_counts': '窗口 {0}/{1} · 提亮 {2} · 压暗 {3}',
    'signed_counts': '同相位边缘 · 提亮 {0} px · 压暗 {1} px',
    'rim_recheck': '复核后重测边缘 · {0} px',
    'balance_unconfirmed': '未确认连续且方向相反的亮暗带',
    'balance_covered': '没有可独立修正的剩余像素',
    'dark_rim': '局部深色边缘',
    'line_screen': '单向线纹恢复',
    'line_rim': '单向线纹边缘',
    'line_missing': '框内外缺少连续同相的线纹，或未见明显衰减或噪声增加',
    'line_stats': '线距 {0} px · 内外相位差 {1}°',
    'dark_count': '局部深色边缘 {0} 像素',
    'dark_counts': '各边改动 {0} px',
    'dark_rect': '上 {0} · 右 {1} · 下 {2} · 左 {3} px',
    'soft_support': '没有两条边同时支持更宽的过渡',
    'soft_fit': '柔边宽度 {0} px · 借用参照 {1} 边',
    'soft_confirmed': '跨边复核通过 {0} 边',
    'dark_prior': '已处理、不可写或提亮量不足一个灰度级',
    'dark_no_base': '缺少足够长且底色稳定的边段',
    'dark_no_dip': '未确认比内部更深的连续窄带',
    'dark_flat': '未检出网点 · 局部深色边缘 {0} 像素',
    'dark_gate': '单一网格或未检出网点，12% < 不透明度 < 86%，边长至少 12 px',
    'dark_method': '逐段比较原图和反算后的内外底色。暗带须沿边连续并向内恢复，单排暗点还需其他边佐证。避开线稿和已改动的像素。',
    'tone_rim': '无网点亮度边缘',
    'tone_counts': '稳定窗口 {0} · 通过 {1}',
    'tone_no_support': '边缘两侧缺少稳定且接近的底色',
    'tone_no_band': '未找到可安全提亮的连续暗带',
    'tone_grid': '已确认网点，沿用网点边缘流程',
    'segment': '分段边缘',
    'phase_rim': '同相位边缘',
    'initial': '初始边缘反算',
    'white': '白区亮度',
    'noisy': '白区降噪',
    'pale': '浅网点边缘',
    'narrow': '窄边修正',
    'gradient': '渐变网点边缘',
    'paper_rim': '白底边缘',
    'strip': '窄框同相位',
    'corner': '角部白底',
    'span': '局部白底',
    'span_missing': '未找到连续且无明显网纹的白底边段',
    'span_unpaired': '局部高光偏灰，缺少另一条边的独立佐证',
    'span_protected': '候选区受保护或补偿不足一个灰度级',
    'span_pairs': '偏灰白底 · 通过交叉验证的边 {0}/{1}',
    'white_short': '框内近边白底样本不足',
    'noisy_short': '同一白区的有效内外配对不足',
    'paper_need': '实测 {0}，至少需要 {1}',
    'halo': '白底灰边',
    'corner_near': '近距复核 · 修正 {0} 个角 · {1} 像素',
    'corner_no_paper': '角外和角内缺少一致的白底参照',
    'corner_no_dip': '未检出可独立提亮的连续角部灰痕',
    'mild_count': '其中轻微灰边 {0} 像素',
    'paired': '窄框边缘与网点',
    'band': '局部暗边',
    'fallback': '平涂回退检查',
    'fallback_edge': '回退 · 边缘',
    'fallback_tone': '回退 · 白底',
    'fallback_spot': '回退 · 散点',
    'verify': '框内外同相位',
    'polygon': '多边形轮廓反算',
    'chroma': '色度校准',
    'title': '像素诊断',
    'box': '框 {0} / {1}',
    'changed': '有改动',
    'ran': '已执行',
    'all': '全部',
    'analysis': '仅分析',
    'optics_short': '缺少可供复核的可靠透过率估计。',
    'optics_clean': '未确认需要进一步修正的边缘偏差。',
    'optics_conflict': '局部证据不一致，未采纳候选修正。',
    'off': '未运行',
    'still': '无改动',
    'list': '处理流程',
    'count': '像素',
    'orig': '原图',
    'out': '结果',
    'lit': '高亮',
    'mask': '仅遮罩',
    'fit': '适应',
    'brighter': '提亮',
    'darker': '压暗',
    'color': '色度',
    'waiting': '正在记录各模块的像素变化…',
    'empty': '请选择一个选框。',
    'guide': '单击锁定像素，拖动平移，滚轮缩放。',
    'pin': '已锁定 · 再点解锁',
    'other': '此像素不属于当前框。',
    'untouched': '该像素没有可见变化。',
    'unique': '每步单独计数，最终变化按像素去重。',
    'diff': '处理前后',
    'zero': '已执行，没有改变当前框内的 8 位像素值。',
    'measure': '本步骤只测量或判断，不直接写入像素。',
    'skip': '此框未进入该步骤。',
    'total': '最终 {0} px',
    'no_period': '未检出网点',
    'track': '执行 {0} · 改动 {1}',
    'err': '诊断未完成',
    'hint': '悬停查看步骤和数值，单击可锁定。',
    'metering': '自适应测光',
    'texture': '网点纹理恢复',
    'rim': '自适应边缘恢复',
    'paper': '白底与残留修正',
    'fallbacks': '平涂回退',
    'finish': '色度校准与合成',
    'meter': '边界测光',
    'peer_meter': '同类框测光参考',
    'edge_inverse': '滤波前边缘反算',
    'pre': '本步前',
    'post': '本步后',
    'split': '滑动对比',
    'slide': '拖动分隔线比较本步前后，↑ ↓ 切换步骤。',
    'rules': '模块说明',
    'values': '像素记录',
    'when': '进入条件',
    'how': '执行策略',
    'why': '当前框',
    'finalwhen': '当前框参与页面合成',
    'finalhow': '比较当前框拥有的像素与原图，其他框的修改不计入。',
    'unknown': '未记录更具体的原因',
    'weak_sample': '有效样本不足或亮度估计不一致',
    'outside_prior': '估计无需上调或升幅超过 4 个百分点',
    'mixed_only': '亮区占比超过 90% 或内部不足 20 像素',
    'no_agreement': '有效边不足两条或亮度差不一致',
    'headroom': '高光限制后可上调不足 0.2 个百分点',
    'no_ref': '无可用的同页参考',
    'micro_short': '极小窄框可用样本不足',
    'micro_reject': '框外两侧和框内两半未能确认同一网格',
    'micro_ink': '可能有笔画穿过或两侧底色差异过大',
    'micro_samples': '极小窄框 · 两侧样本 {0} / {1} · 框内 {2}',
    'micro_phase': '最低信噪比 {0} · 最大相位差 {1}°',
    'micro_tone': '估计底色偏暗 {0} 级',
    'micro_rim': '其中距边缘 1.5 px 以内 {0} 像素',
    'small_missing': '小框采样窗口未找到一致的双向周期',
    'small_size': '小框 {0} px 窗口 · 一致 {1}/{2}',
    'small_count': '小框内部样本 {0}/{1}',
    'small_deep': '深部样本 {0}/{1}',
    'small_peer': '与同页周期一致',
    'small_solo': '使用本框周期',
    'small_filter': '近邻网点降噪',
    'weak_clean': '相位已确认，无需调整',
    'weak_period': '弱网点候选 · 一致窗口 {0}/{1} · {2} px',
    'split_pass': '两半均通过',
    'phase_mismatch': '未验证出唯一匹配的周期',
    'few_white': '内部灰度超过 235 的像素不足',
    'no_white': '没有连续可靠的白底参照',
    'geometry': '尺寸、不透明度或边缘拟合未满足要求',
    'strip_rejected': '未通过窄条候选检查',
    'no_grid': '未确认主网格',
    'has_grid': '已有网格或弱候选',
    'manual': '使用手动不透明度',
    'known': '已有常规测光或检测估计',
    'custom': '自定义内框走轮廓分支',
    'rect': '使用矩形内框',
    'oversize': '大框分块反算',
    'no_phase': '未进入单一局部网点路径',
    'multi': '检测到多套网格',
    'not_flat': '当前框未回退平涂',
    'no_extra': '没有待应用的追加校正',
    'not_selected': '未采用此候选分支',
    'parent': '前置步骤未进入或未产生有效候选',
    'applied': '已改动 {0} 像素',
    'sample_count': '样本 {0}',
    'sides': '有效边 {0}',
    'strip_check': '弱网点复查 · 修正 {0} 条边 · {1} 个窗口',
    'strip_unconfirmed': '窄框网点未通过内外相位验证',
    'strip_no_sample': '可用的框内外网点样本不足',
    'strip_no_dip': '未找到可独立修正的连续暗带',
    'compact_sides': '其中窄框补采 {0} 条边',
    'est': '估计 {0}',
    'fits': '局部拟合 {0}',
    'refs': '参考框 {0}',
    'thin_retry': '超窄框复测 {0} px · 通过 {1}/2 段',
    'thin_part': '第 {0} 段',
    'thin_mid': '深部',
    'thin_lack': '样本不足',
    'thin_skip': '未通过',
    'thin_whole': '整框',
    'thin_count': '超窄框内部采样 {0}/{1}',
    'thin_short': '超窄框有效面积不足',
    'local_trial': '已使用本框周期候选',
    'split_fail': '两半未同时通过',
    'end_sample': '超窄框短边补采通过 {0} 端',
    'bright_need': '亮像素 {0}，至少需要 {1}',
    'bright': '亮像素 {0}',
    'ok': '已采用',
    'notrun': '本框未进入，无本步图像。',
    'prior': '反算初值 {0}',
    'accepted': '通过',
    'period': '主周期 {0} px',
    'auto_mode': '自动测光',
    'no_weak': '没有弱网点候选',
}

STEPS = {
    'meter': ('metering', '常规尺寸选框', '比较边界内外的稳定样本，估计不透明度。'),
    'detect': ('analysis_grid', '常规尺寸，选择网点', '从原始亮度检测周期和两个网纹方向。'),
    'peer': ('analysis_grid', '弱候选得到同页至少两处独立支持', '只确认本框测得的候选周期。'),
    'peer_meter': ('metering', '自动测光缺样且无检测估计或手动值，其他同类框有足够的相近样本', '排除自身和手调框，参考值一致时取加权中位数。小框和窄框仍优先使用本框的有效测量。'),
    'small': ('metering', '自动测光无可靠值，短边 ≥ 4 px，长边 ≤ 16 px，长宽比 ≤ 3', '比较中心亮度与多条边外的亮度分位数。'),
    'narrow_meter': ('metering', '小框范围外，自动测光缺样，无网格及弱候选，矩形短边 6.5–16 px，长宽比 ≥ 1.6', '混合白底至少两边一致才提高初值，保留高光余量。'),
    'calibrate': ('rim', '矩形有主网格且不透明度大于零', '测量初始边缘模型，保留校准前的纹理参照。'),
    'inverse': ('base', '常规框或大矩形', '用不透明度和柔边覆盖率反算亮度，手动值优先。'),
    'ink': ('base', '主网格有效', '保护与规则网点不同的深色线条。'),
    'local': ('analysis_grid', '常规框且不透明度大于零', '检查局部周期，也检查整框漏检的网点。'),
    'edge_inverse': ('rim', '矩形有主网格，短边 ≥ 12 px，12% < 不透明度 < 86%', '在同相位滤波前，按边估计透过率误差。'),
    'paired_check': ('analysis_grid', '矩形有主网格且仅一个局部拟合', '按短边与周期比、长度、投票和有效像素筛选窄条。'),
    'phase_strength': ('texture', '局部网格拟合有效，进入同相位采样', '根据噪声和纸面起伏确定强度。超窄框可分段复测。普通框对未分配权重的连续区域复查亮度、双向相位和噪声。强度图显示最终权重。'),
    'phase': ('texture', '同相位样本可用且综合强度大于零', '写入基础滤波结果，供亮度、边缘和白底测量使用。'),
    'phase_commit': ('texture', '同相位评估保留了内部增量', '边缘和白底测量结束后再写入整框补强和局部补滤。局部补滤跳过已有改动。'),
    'adaptive': ('texture', '同相位样本可用且综合强度大于零', '基础滤波和补滤共用同相位样本。普通框局部复测通过后，只补滤尚未改动的内部。预览合并初次与延迟写入，按灰度净变化计数。权重非零时，取整后灰度也可能不变。'),
    'tone': ('texture', '主网格有效，短边 ≥ 10 px，8% < 不透明度 < 92%', '校准网点亮度和亮部裁切。'),
    'contrast': ('texture', '有主网格、单一拟合且相位采样成功', '根据周围网点恢复纹理对比度。'),
    'secondary': ('texture', '保留一个主拟合，还有额外候选周期', '验证第二种网点，只修正主滤波没改到的区域。'),
    'polygon': ('base', '自定义内框', '沿实际轮廓分块反算，外框限制写回。'),
    'balance_rim': ('rim', '已确认单一网格，边缘内外有足够的同相位样本', '小框各边共用相位和相近底色的参照，逐边判断。轮廓和内侧呈相反偏差时分别压暗或提亮，跳过已修正位置。'),
    'dark_rim': ('rim', TEXT['dark_gate'], TEXT['dark_method']),
    'line_screen': ('texture', '矩形未确认双向网格，短边至少 10 px，框内外线纹同相且有衰减或噪声增加。', '从框外估计线距和方向，分两半验证连续性，保留局部底色和墨线。'),
    'line_rim': ('rim', '单向线纹通过验证，边缘两侧有可用样本。', '沿同一相位减弱边缘亮暗带，跳过已有修正。'),
    'tone_rim': ('rim', '网点复核后仍回退平涂，不透明度在 12% 和 86% 之间', '沿轮廓比较内外底色。仅提亮有连续暗带证据的窄边缘，避开线稿和已修正像素。'),
    'segment': ('rim', '有可处理的矩形或多边形边界', '逐段比较边界两侧，校正局部明暗差。'),
    'phase_rim': ('rim', '已确认主网格或后续复核通过', '分段比较内外同相位样本，提亮暗边、压暗亮边。两组网点都支持时才调整对比度。'),
    'initial': ('rim', '矩形有校准候选，或多边形主网格满足透明度范围', '合并初始边缘估计与已修正结果，避免重复补偿。'),
    'white': ('paper', '短边 ≥ 12 px，6% < 不透明度 < 91%', '根据连续白底补光，与降噪分支同源，每像素只取较强项。'),
    'noisy': ('paper', '短边 ≥ 15 px，6% < 不透明度 < 91%', '从原始白底参照检测灰斑，只显示胜出的增量。'),
    'pale': ('rim', '主网格有效，无多网格冲突', '校正浅色网点附近的残边。'),
    'narrow': ('rim', '单一主网格或窄框网点通过局部相位验证，12% < 不透明度 < 86%', '逐边复查暗带。弱网点按可用样本调整要求，相邻窗口和不同深度均支持时才提亮，跳过已修正像素。'),
    'gradient': ('rim', '进入单网格边缘细化', '检查渐变背景上的边缘，已有补偿不重复叠加。'),
    'paper_rim': ('rim', '主网格有效，无多网格冲突', '检查网点过渡到纸白处的边线。'),
    'strip': ('texture', '窄框回退平涂且有弱候选，或短边 3.5 至不足 6.5 px 的小矩形有可靠主网格但深部样本不足', '验证两个方向的网点相位。极小窄框还要比较框外两侧和框内两半，沿长边滤除噪声。仅在自动测光、两侧底色一致且内部持续偏暗时补亮，跳过已有改动。'),
    'corner': ('paper', '矩形短边 8 至不足 15 px 或有单一主网格', '常规取样未通过时，普通单网格矩形可在灰边修正后复核近处白底。只修正两边共同支持的灰痕或已确认灰边的延伸，避开已有改动。'),
    'span': ('paper', '单一或无网格，12% < 不透明度 < 86%', '沿边寻找连续白底，绕开已提亮区域。高光偏灰时，需先按网点周期排除浅网纹，再由不同边互相验证纸白、亮度损失和边缘暗带。'),
    'halo': ('paper', '局部白底检查后', '检查连续灰边。轻微灰边需两侧接近纸白，边界连续变暗。按两侧亮度局部补偿，避开笔画、网点和已有修正。'),
    'paired': ('rim', '单主网格且窄条候选通过', '使用滤波前的参照联合处理窄框边缘和网点。'),
    'band': ('rim', '单主网格矩形，未采用窄条分支', '在局部窗口内检查残留的暗带。'),
    'fallback': ('paper', '网点未确认且无弱候选和局部网点，矩形短边 ≥ 6.5 px 或超窄框可用面积充足', '逐边检查内外白底。超窄框按可用面积调整亮像素要求。常规采样不足时单独检查两端，仅轻微提亮与框外白底连通的残留。'),
    'fallback_edge': ('paper', '回退白底检查得到可用候选', '仅提亮得到多行支持的边缘凹陷。'),
    'fallback_tone': ('paper', '回退检查确认有连续白底', '局部补偿亮度，保护重复纹理、渐变和浅线。'),
    'fallback_spot': ('paper', '回退白底内有孤立暗点候选', '只修正周围更亮的小暗点，三路补偿取最大值。'),
    'verify': ('texture', '矩形回退平涂，且有周期候选或适合小框复核', '先做双向验证，检查框内外信噪比和相位差。常规验证未通过时，若框外网格可靠，可按方向和局部窗口复核。局部复核用框内 SNR 调节强度，只处理相位吻合且尚未修改的内部像素。'),
    'chroma': ('finish', '不透明度大于零，框已进入页面合成', '参考原图色度，校正当前框获得的像素。'),
    'final': ('finish', TEXT['finalwhen'], TEXT['finalhow']),
}
MODULES = (*OWNER,'final')
STAGES = dict(zip(GROUPS,('meter','grid','base','tex','edge','paper','end')))


def word(key,*args):
    if key.startswith('rgb_'):
        from color_steps import label
        return label(key,*args)
    if key not in TEXT:
        from edge_steps import label
        return label(key,*args)
    return tr(TEXT[key],*args)



def status(trace, name):
    if trace.count(name):
        return 'changed'
    if name in trace.groups or name=='adaptive':
        ran=trace.ran[name]
        if not ran:return 'off'
        return 'analysis' if all(k in trace.checks for k in ran) else 'still'
    if name in trace.checks:
        return 'analysis'
    return 'still' if name in trace.history or name=='final' else 'off'


def _skipped(t, name):
    """Use recorded branch inputs, never infer rejection from a zero count."""
    f=t.facts
    if f['tiled'] and name in GROUPS['metering']+GROUPS['analysis_grid']+GROUPS['texture']+('inverse','ink','calibrate','edge_inverse'):
        return 'oversize'
    if name in ('line_screen','line_rim'):
        if f['custom']:return 'custom'
        if f['has_grid'] or f.get('edge_period'):return 'has_grid'
        if name=='line_rim':return 'parent'
        return 'geometry'
    if name=='balance_rim':
        if f.get('paper_fits',0)>1 or len(t.report.get('phase_grids',()))>1:return 'multi'
        if not f.get('has_grid') and not f.get('edge_period'):
            if t.report.get('micro_phase_pixels'):return 'not_selected'
            if t.report.get('surface_used')!='flat':return 'not_flat'
        return 'geometry'
    if name=='dark_rim':
        if f.get('paper_fits',0)>1 or len(t.report.get('phase_grids',()))>1:return 'multi'
        if not .12<t.report['opacity_used']<.86:return 'geometry'
        return 'not_selected'
    if name=='tone_rim':
        if f['has_grid'] or t.report.get('micro_phase_pixels'):return 'tone_grid'
        if t.report.get('surface_used')!='flat':return 'not_flat'
        return 'geometry'
    if name=='polygon' and not f['custom']:return 'rect'
    if name=='initial' and not f['has_grid'] and not f['custom']:
        if t.report.get('surface_used')!='flat':return 'not_flat'
        if f['short']<12. or not .12<t.report['opacity_used']<.86:return 'geometry'
        return 'not_selected'
    if name in ('small','narrow_meter'):
        if f['manual']:return 'manual'
        if f['detector'] or f['samples']:return 'known'
        if name=='narrow_meter' and f['custom']:return 'custom'
        if name=='narrow_meter' and (f['weak'] or f['has_grid']):return 'has_grid'
        return 'geometry'
    if name=='peer_meter' and not f['near']:return 'no_ref'
    if name=='peer':
        return 'not_selected' if f['weak'] else 'no_weak'
    if t.report['opacity_used']==0:return 'geometry'
    if name in ('calibrate','edge_inverse','paired_check','secondary','strip','corner',
                'paired','band','verify','fallback') and f['custom']:return 'custom'
    if name in ('ink','calibrate','edge_inverse','tone','contrast','secondary','paired_check',
                'phase_rim','pale','narrow','gradient','paper_rim','paired','band','initial') and not f['has_grid']:
        return 'no_grid'
    if name in ('phase','phase_strength','adaptive','contrast','paired_check','secondary'):
        if f.get('fits')!=1:return 'no_phase'
        if name=='secondary' and not f.get('rejected'):return 'no_extra'
    if name in ('pale','narrow','gradient','paper_rim','strip','corner','halo','span',
                'paired','band','fallback') and f.get('paper_fits',0)>1:return 'multi'
    if name in ('initial','phase_commit'):return 'no_extra'
    if name in ('verify','strip','fallback'):
        if not f.get('flat_route'):return 'not_flat'
        if name=='verify' and not (f.get('references') or f.get('local_trial')):return 'no_ref'
        if name=='strip' and not f['weak']:return 'no_weak'
        if name=='fallback' and f['weak']:return 'has_grid'
    if name.startswith('fallback_'):return t.reasons.get('fallback','parent')
    if name in ('band','paired') and 'paired' in f:return 'not_selected'
    if name in ('corner','strip') and not f.get('thin',True):return 'geometry'
    if name in ('span','halo','band','paired','fallback','corner','strip') and not .12<t.report['opacity_used']<.86:
        return 'geometry'
    return 'unknown'


def _gap_stats(items,f,r):
    if f.get('gap_candidates'):
        items.append(word('gap_stats',f['gap_verified'],f['gap_candidates'],
                          f"{r.get('phase_gap_pixels',0):,}"))


def _strip_recheck(r):
    mode=r.get('strip_recheck')
    if mode in ('core','guided'):
        return note('strip_'+mode,f"{r.get('strip_recheck_pixels',0):,}")


def _strip_trials(items,f,r):
    trials=f.get('strip_trials',())
    local=f.get('strip_trials_local',())
    if (trials or local) and r.get('strip_recheck')=='guided':
        items.append(note('strip_standard'))
    _trial_details(items,trials,local)


def _micro_stats(items,f,r):
    if 'micro_samples' not in f:return
    items.append(word('micro_samples',*f['micro_samples']))
    if 'micro_check' in f:
        snr,gap=f['micro_check']
        items.append(word('micro_phase',f'{snr:.2f}',f'{gap:.1f}'))
    if 'micro_loss' in f:items.append(word('micro_tone',f"{f['micro_loss']:.1f}"))
    if 'micro_rim_pixels' in r:items.append(word('micro_rim',r['micro_rim_pixels']))


def _small_stats(items,f,r):
    for size,votes,total in f.get('small_windows',()):
        items.append(word('small_size',size,votes,total))
    if 'small_peer' in f:items.append(word('small_peer' if f['small_peer'] else 'small_solo'))
    if r.get('small_grid_local'):items.append(word('small_filter'))


def _direction_stats(items,t,*,detail=False):
    r=t.report
    if not r.get('phase_local_pixels'):
        if detail and t.facts.get('phase_local_checked'):
            items.append(tr('已分方向复核，未采用局部修正'))
        return
    axes=' + '.join(map(str,r['phase_local_used']))
    items.append(tr('局部同相位 · 方向 {0} · 采用 {1} 个窗口',axes,r['phase_local_windows']))
    if detail:
        a,b=r['phase_local_snr']
        items.append(tr('框内 SNR（调节强度）· 方向 1 为 {0} · 方向 2 为 {1}',f'{a:.2f}',f'{b:.2f}'))
    else:
        # In the summary, match the net verify count after overlapping boxes.
        # The step view already starts with this count.
        items.append(word('applied',f"{t.count('verify'):,}"))


def _corner_stats(items,f):
    counts=f.get('corner_near_counts')
    if counts and sum(counts):
        items.append(word('corner_near',sum(n>0 for n in counts),sum(counts)))


def _soft_stats(items,r):
    if r.get('soft_rim_pixels'):
        items.append(word('dark_rect',*r['soft_rim_counts']))
        items.append(word('soft_fit',r['soft_rim_sigma'],r['soft_rim_borrowed']))
        if r.get('soft_rim_confirmed'):
            items.append(word('soft_confirmed',r['soft_rim_confirmed']))


def _phase_stats(items,t):
    overlap=t.report.get('rim_contested',0)
    if overlap:
        phase=t.report.get('rim_phase_won',0)
        kept=t.report.get('rim_preserved',0)
        items.append(tr('冲突 {0} px · 同相位采用 {1} px · 分段采用 {2} px',overlap,phase,overlap-phase-kept))
        if kept:
            items.append(note('rim_kept',kept))
    change=t.layers.get('phase_rim')
    if change is not None and change.indices.size:
        up=int((change.after>change.before).sum())
        items.append(word('signed_counts',up,change.indices.size-up))


def _balance_stats(items,f,r):
    if f.get('balance_tone'):
        items.append(word('balance_tone'))
    if f.get('rim_recheck'):
        items.append(word('rim_recheck',f"{f['edge_period']:.3f}"))
    if f.get('compact_requested'):
        items.append(word('compact_rim',f['compact_edges'],f['compact_requested'],
                          r.get('compact_rim_pixels',0)))
    if f.get('balance_checked'):
        items.append(word('balance_counts',f['balance_accepted'],f['balance_checked'],
                          r.get('balance_up',0),r.get('balance_down',0)))


def stage_details(t,name):
    key=STAGES[name]
    ran=t.ran[name]
    f,r=t.facts,t.report
    items=[word('stage_count',len(ran),len(t.groups[name]))]
    if name in ('analysis_grid','texture','rim'):
        _grid_source(items,r)
    if name=='texture':
        recheck=_strip_recheck(r)
        if recheck:items.append(recheck)
        _deferred_stats(items,r)
        _prediction_stats(items,r)
    if name in ('texture','rim') and r.get('line_pixels'):
        items.append(word('line_stats',f"{r['line_period_px']:.3f}",r['line_phase_deg']))
    if name=='metering':
        items.extend([word('sample_count',f['samples']),word('refs',f['near']),
                      tr('不透明度 {0}',f"{r['opacity_used']:.2%}")])
        if f['manual']:items.append(word('manual'))
        elif not f['near']:items.append(word(t.reasons.get('peer_meter','no_ref')))
    if name=='analysis_grid':
        items.append(word('period',f"{f['grid_period']:.3f}") if f['has_grid'] else word('no_grid'))
        items.append(word('fits',f.get('fits',0)))
        if r.get('page_screen_peers'):items.append(word('refs',r['page_screen_peers']))
    if name=='texture':
        _direction_stats(items,t)
        _micro_stats(items,f,r)
        _small_stats(items,f,r)
    if name=='texture' and 'phase_weighted' in f:
        _gap_stats(items,f,r)
        _strip_trials(items,f,r)
        items.append(word('weighted',f"{f['phase_weighted']:,}"))
        if f.get('phase_verified'):items.append(word('phase_verified'))
        if 'sparse_phase_pairs' in r:items.append(word('phase_sparse')+' · '+word('phase_pairs',*r['sparse_phase_pairs']))
    if name=='texture' and f.get('trials_local'):
        for check in f['trials_local']:
            items.append(word('thin_retry',f"{check['period']:.3f}",sum(p['passed'] for p in check['parts'])))
    if name=='paper':_corner_stats(items,f)
    if name=='paper' and f.get('span_candidates'):
        items.append(word('span_pairs',f['span_paired'],f['span_candidates']))
    if name=='paper' and f.get('mild_halo_pixels'):
        items.append(word('mild_count',f['mild_halo_pixels']))
    if name=='paper' and 'end_samples' in f:
        items.append(word('end_sample',f['end_samples']))
    if name=='paper' and f.get('compact_sides'):
        items.append(word('sides',f['anchors']))
        items.append(word('compact_sides',f['compact_sides']))
    if name=='rim':
        if r.get('border_checked'):items.append(tr('采用 {0}/{1} 段',r.get('border_windows',0),r['border_checked']))
        _soft_stats(items,r)
        _phase_stats(items,t)
        _balance_stats(items,f,r)
    if name=='rim' and 'tone_stable' in f:
        items.append(word('tone_counts',f['tone_stable'],f['tone_accepted']))
    if name=='rim' and 'strip_edge_sides' in f:
        items.append(word('strip_check',f['strip_edge_sides'],f['strip_edge_windows']))
    if name=='rim' and f.get('last_pass') in ('band','paired'):
        items.append(word(f['last_pass']))
    if not ran:
        items.append(word('selected_rule'))
    elif not t.count(name) and any(t.count(k) for k in ran):
        items.append(word('net_zero'))
    else:
        items.extend(word(k) for k in ran if t.count(k) or k in t.checks)
    how=word('m_'+key)
    if len(ran)>1 and t.count(name):how+=' '+word('stage_effect')
    return word('g_'+key),how,' · '.join(items)


def _trial_details(items,trials,local=()):
    for trial in trials:
        entry=f"{trial['period']:.3f} px"
        if 'required' in trial:
            key='small_count' if trial.get('small_grid') else 'thin_count'
            entry+=' · '+word(key,trial['inner'],trial['required'])
        if trial.get('too_small'):
            entry+=' · '+word('thin_short')
        elif 'inner_snr' not in trial:
            if trial['outer']<96:entry+=f" · n = {trial['outer']} < 96"
            elif 'required' not in trial:entry+=f" · n = {trial['inner']} < 96"
        else:
            entry+=f" · SNR {trial['outer_snr']:.2f}/2.1, {trial['inner_snr']:.2f}/2.7"
        if 'phase' in trial:entry+=f" · Δφ {trial['phase']:.1f}°/32°"
        minimum=trial.get('deep_required',96)
        if trial.get('small_grid') and 'deep' in trial:
            entry+=' · '+word('small_deep',trial['deep'],minimum)
        elif trial.get('deep',minimum)<minimum:entry+=f" · n = {trial['deep']} < {minimum}"
        if (trial.get('small_grid') or trial.get('local_retry')) and trial.get('split_ok'):entry+=' · '+word('split_pass')
        if trial.get('split_ok') is False:entry+=' · '+word('split_fail')
        if 'deep_snr' in trial:entry+=f" · SNR {trial['deep_snr']:.2f}/1.9"
        if trial.get('accepted'):entry+=' ✓'
        items.append(entry)
    for check in local:
        parts=check['parts']
        passed=sum(p['passed'] for p in parts)
        items.append(word('thin_retry',f"{check['period']:.3f}",passed))
        def score(value,minimum):
            if value is None:return word('thin_lack')
            return f"{value[0]:.2f}/{minimum:.2f} Δφ {value[1]:.1f}°"
        items.append(word('thin_whole')+' SNR '+score(check['whole'],2.7))
        for i,p in enumerate(parts,1):
            tag='✓' if p['passed'] else word('thin_skip')
            items.append(f"{word('thin_part',i)} {tag} · SNR "+score(p['snr'],p['minimum'])+
                         ' · '+word('thin_mid')+' '+score(p['deep'],p['deep_min']))


def _grid_source(items,r):
    source=r.get('grid_source')
    if source in ('box','page','local','verified','mixed','none'):
        items.append(note('grid_'+source))


def _deferred_stats(items,r):
    if r.get('phase_protected_pixels'):
        items.append(note('deferred',f"{r['phase_protected_pixels']:,}"))
    if r.get('phase_conflict_pixels'):
        items.append(note('opposed',f"{r['phase_conflict_pixels']:,}"))


def _prediction_stats(items,r):
    if r.get('phase_predict_pixels'):
        items.append(note('prediction',f"{r['phase_predict_pixels']:,}"))


def details(t,name):
    """Share ownership and execution information across all restoration modes."""
    gate,method,why=_details(t,name)
    f=t.facts
    extra=[]
    if name=='final' and 'touched' in f:
        extra.append(note('audit',*(f"{f[k]:,}" for k in ('owned','touched','revisited'))))
        if f['replaced']:extra.append(note('overlap',f"{f['replaced']:,}"))
    elif name in t.groups:
        states=[status(t,key) for key in t.groups[name]]
        extra.append(note('stage_edits',*(states.count(key) for key in ('changed','analysis','still','off'))))
    elif getattr(t,'later',{}).get(name):
        extra.append(note('revisited',f"{t.later[name]:,}"))
    if f.get('owned')==0 and status(t,name)=='still':
        extra.append(note('none_owned'))
    return gate,method,'\n'.join((why,*extra))


def _details(t,name):
    if t.color:
        import color_steps
        return color_steps.details(t,name,status(t,name),word)
    if t.edged:
        import edge_steps
        if edge_steps.handles(t,name):
            return edge_steps.details(t,name,status(t,name),word)
    if t.flat or name in ('transmission','border','rim_local','side_response'):
        from v2_steps import describe
        decision=describe(t,name,status(t,name),word)
        if decision:return decision
    if name in GROUPS:return stage_details(t,name)
    group,condition,method=STEPS[name]
    state=status(t,name)
    f,r=t.facts,t.report
    if name=='initial' and not f.get('has_grid') and not f.get('custom'):
        condition='无网点矩形回退平涂，短边至少 12 px，至少两条边的柔化宽度一致。'
        method='逐边估算透明度过渡。只有一条可靠边时，用其他边的内外样本交叉验证，沿长边分段修正，避开墨线。'
    if name=='balance_rim' and (f.get('balance_tone') or
                                (state=='off' and not f.get('has_grid') and not f.get('edge_period'))):
        condition='网点复核后回退平涂，不透明度在 12% 和 86% 之间，轮廓两侧底色稳定且接近。'
        method='逐段核对轮廓两侧相反的明暗偏差。只校正连续出现的亮暗带，避开墨线和已修正像素。'
    recheck=_strip_recheck(r) if name in ('phase_strength','phase_commit','adaptive') else None
    decision=t.reasons.get(name)
    if state=='off':
        decision=decision or _skipped(t,name)
    elif recheck:
        # A deferred strip refinement can succeed even if the initial pass was skipped.
        decision=None
    elif name=='verify' and (r.get('phase_local_pixels') or f.get('phase_local_checked')):
        if decision=='phase_mismatch':decision=None
    elif name=='balance_rim' and state=='still':
        if not f.get('balance_writable',True) or f.get('balance_accepted'):
            decision='balance_covered'
        elif not f.get('balance_checked'):
            decision='compact_missing' if f.get('compact_requested') else 'balance_short'
        else:
            decision='balance_unconfirmed'
    elif name=='dark_rim' and state=='still':
        decision='dark_prior' if f.get('dark_passed') else ('dark_no_dip' if f.get('dark_stable') else 'dark_no_base')
    elif name=='tone_rim' and state=='still':
        decision='tone_no_band' if f.get('tone_stable') else 'tone_no_support'
    elif state=='still' and not decision and name!='final':
        decision='phase_mask' if name in ('phase','adaptive','phase_commit') and f.get('phase_weighted') else 'unknown'
    items=[word('applied',f"{t.count(name):,}") if state=='changed' else word(state)]
    if name in ('line_screen','line_rim') and r.get('line_pixels'):
        items.append(word('line_stats',f"{r['line_period_px']:.3f}",r['line_phase_deg']))
    if state=='off' and name=='narrow_meter' and t.flat and decision=='geometry':
        items.append(note('grid_only'))
    elif decision and state!='changed':
        items.append(word(decision))
    if name=='corner':_corner_stats(items,f)
    if name=='span' and f.get('span_candidates'):
        items.append(word('span_pairs',f['span_paired'],f['span_candidates']))
    if name=='white' and 'white_near' in f:
        items.append(word('paper_need',f['white_near'],10))
    if name=='noisy' and 'noisy_pairs' in f:
        items.append(word('paper_need',f['noisy_pairs'],8))
    if recheck:items.append(recheck)
    if name in ('adaptive','phase_commit'):_deferred_stats(items,r)
    if name in ('adaptive','phase','phase_strength'):_prediction_stats(items,r)
    if name in ('local','verify','adaptive','phase_strength','phase','phase_commit','final'):
        _grid_source(items,r)
    if name=='initial':_soft_stats(items,r)
    if name=='phase_rim':_phase_stats(items,t)
    if name=='balance_rim':_balance_stats(items,f,r)
    if name=='dark_rim' and 'dark_counts' in f:
        counts=f['dark_counts']
        items.append(word('tone_counts',f['dark_stable'],f['dark_passed']))
        if any(counts):
            if len(counts)==4 and not f['custom']:items.append(word('dark_rect',*counts))
            else:items.append(word('dark_counts',' / '.join(map(str,counts))))
    if name=='tone_rim' and 'tone_stable' in f:
        items.append(word('tone_counts',f['tone_stable'],f['tone_accepted']))
    if name=='strip':_micro_stats(items,f,r)
    if name in ('local','verify') and f.get('weak_local'):
        count,total,period=f['weak_local']
        items.append(word('weak_period',count,total,f'{period:.3f}'))
    if name=='local':
        _strip_trials(items,f,r)
    if name in ('meter','small','narrow_meter','peer_meter'):
        items.append(word('sample_count',f['samples']))
        if name=='narrow_meter':
            if 'votes' in f:items.append(word('sides',f['votes']))
            if 'estimate' in f:items.append(word('est',f"{f['estimate']:.2%}"))
        if name=='peer_meter':items.append(word('refs',f['near']))
        if (r.get('small_tone') and name=='small') or (r.get('narrow_tone') and name=='narrow_meter'):
            items.append(word('ok'))
        prior={'small':r.get('small_tone_prior',f['prior']),
               'narrow_meter':r.get('narrow_tone_prior',f['prior']),
               'meter':f['raw_prior']}.get(name,f['prior'])
        items.append(word('prior',f"{prior:.2%}"))
    elif name=='phase_rim' and f.get('rim_recheck'):
        items.append(word('rim_recheck',f"{f['edge_period']:.3f}"))
    elif name in ('detect','peer','ink','calibrate','edge_inverse','phase_rim'):
        if name=='peer' and 'page_screen_peers' in r:items.append(word('refs',r['page_screen_peers']))
        items.append(word('period',f"{f['grid_period']:.3f}") if f['has_grid'] else word('no_grid'))
    elif name=='inverse':
        items.append(word('manual' if f['manual'] else 'auto_mode'))
    elif name=='phase' and r.get('strip_recheck') in ('core','guided'):
        # Only the later pass supplied the measurements and weights.
        if 'fits' in f:items.append(word('fits',f['fits']))
    elif name in ('phase_strength','phase','phase_commit','adaptive') and t.phase_weights is not None:
        if name!='phase':_gap_stats(items,f,r)
        _strip_trials(items,f,r)
        items.append(word('weighted',f"{f['phase_weighted']:,}"))
        if name=='phase_strength':items.append(word('phase_result',f"{t.count('adaptive'):,}"))
        if 'phase_inner' in f:items.append(word('coverage_stats',f['phase_inner'],f['phase_outer']))
        if 'phase_offsets' in f:items.append(word('offset_stats',f['phase_offsets']))
        if f.get('phase_sparse'):items.append(word('phase_sparse'))
        if 'phase_pairs' in f:items.append(word('phase_pairs',*f['phase_pairs']))
        if 'phase_split' in f:items.append(word('phase_split',f"{f['phase_split']:.1%}"))
        if 'phase_regular_gain' in r:items.append(word('phase_capped',f"{r['phase_regular_gain']:.1%}"))
        if 'phase_in' in f:items.append(word('phase_samples',f['phase_in'],f['phase_out']))
        if 'phase_agreement' in f:
            items.append(word('phase_match',f"{f['phase_agreement']:.1%}",f"{f['phase_required']:.0%}"))
        if 'phase_axes' in f:
            items.append(word('phase_axes',' · '.join(f'{a:.2f}/{b:.2f}' for a,b in f['phase_axes'])))
        if f.get('phase_verified'):items.append(word('phase_verified'))
        elif 'phase_limit' in f:
            key='regular_limit' if recheck or f.get('gap_candidates') else 'phase_base'
            items.append(word(key,word('limit_'+f['phase_limit'])))
        elif not recheck and 'phase_agreement' not in f:items.append(word('limit_skip'))
        for trial in f.get('interior_trials',()):
            if 'phase' in trial:items.append(f"Δφ {trial['phase']:.1f}°/32°")
            if not recheck and not trial.get('accepted'):items.append(word('phase_mismatch'))
    elif name=='verify':
        _direction_stats(items,t,detail=True)
        items.append(word('refs',f.get('references',0)))
        _small_stats(items,f,r)
        if f.get('local_trial') and not f.get('weak_local'):items.append(word('local_trial'))
        if f.get('trials'):
            items.append(tr('常规双向验证（SNR 顺序为框外、框内，斜线后为下限）'))
        _trial_details(items,f.get('trials',()),f.get('trials_local',()))
    elif name=='narrow' and 'strip_edge_sides' in f:
        items.append(word('strip_check',f['strip_edge_sides'],f['strip_edge_windows']))
    elif name=='halo' and f.get('mild_halo_pixels'):
        items.append(word('mild_count',f['mild_halo_pixels']))
    elif name in FALLBACK:
        if 'bright_min' in f:items.append(word('bright_need',f['bright'],f['bright_min']))
        elif 'bright' in f:items.append(word('bright',f['bright']))
        if 'end_samples' in f:items.append(word('end_sample',f['end_samples']))
        if 'anchors' in f and not f.get('end_samples'):items.append(word('sides',f['anchors']))
        if f.get('compact_sides'):items.append(word('compact_sides',f['compact_sides']))
    elif name=='paired_check' and r.get('strip_candidate'):
        items.append(word('accepted'))
    elif group=='texture' and name!='line_screen' and 'fits' in f:items.append(word('fits',f['fits']))
    items.append(f"{f['short']:.1f} × {f['long']:.1f} px")
    items.append(tr('不透明度 {0}',f"{r['opacity_used']:.2%}"))
    return tr(condition),tr(method),' · '.join(items)
