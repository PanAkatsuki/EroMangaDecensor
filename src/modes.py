from ui_locale import tr
import surfaces
METHODS={'local':tr('自适应 + 降噪'),'adaptive':tr('自适应'),'v13':'Decensor175 1.3','classic':'Decensor175 1.2'}
COMPARE={'unclean':tr('净化前 · 0%'),'adaptive':tr('自适应 · 无降噪模型'),'uniform':tr('等透明度反算'),'split':tr('基础精修')}


def preview_label(kind,method='local',report=None):
    # 5.5 的网点滤波在 engine55 内执行，不走分区模型。
    if report and report.get('algorithm')=='simple':return tr('分块反算')
    if report and report.get('line_pixels'):
        return tr('网点 · 单向线纹')
    if report and report.get('balance_pixels'):
        if report.get('surface_used')=='flat':
            return tr('平涂回退 · 双向边缘')
        return tr('网点 · 双向边缘')
    if report and report.get('tone_rim_pixels') and report.get('surface_used')=='flat':
        return tr('平涂回退 · 亮度边缘')
    if report and report.get('micro_phase_pixels'):
        return tr('极小窄框 · 同相位')
    if report and report.get('phase_gap_pixels'):
        return tr('网点 · 局部同相位补滤')
    if report and report.get('secondary_phase_pixels'):
        return tr('网点 · 分区同相位')
    if report and report.get('strip_phase_sections') and report.get('phase_pixels'):
        return tr('超窄框 · 局部同相位')
    if report and report.get('small_grid_votes'):
        return tr('小框 · 自适应网点')
    if report and report.get('weak_local_votes'):
        return tr('网点 · 弱周期复核')
    if report and report.get('phase_match_period_px'):
        return tr('网点 · 内外验证')
    if report and report.get('fallback_pixels'):
        return tr('平涂回退 · 白底修正')
    if report and report.get('verified_rim_sides'):
        return tr('窄框 · 网点与窄边修正')
    if report and report.get('local_band_pixels'):
        return tr('网点 · 局部暗边修正')
    if report and len(report.get('strip_edge_sides',()))==1:
        return tr('窄框 · 单边和网点') if report.get('strip_phase_pixels') else tr('窄框 · 单边校正')
    if report and report.get('paired_rim_pixels'):
        return tr('窄框 · 边缘和网点') if report.get('strip_phase_pixels') else tr('窄框 · 双边校正')
    if report and report.get('strip_phase_pixels'):
        return tr('窄框 · 同相位网点')
    if report and report.get('paper_halo_pixels'):
        return tr('网点 · 白底灰边')
    if report and report.get('side_paper_pixels'):
        return tr('网点 · 局部白底')
    if report and report.get('strip_period_px'):
        return tr('窄框 · 白底和网点') if report.get('strip_paper_pixels') else tr('窄框 · 同相位网点')
    if report and report.get('strip_paper_pixels'):
        return tr('窄框 · 白底已校准')
    if report and report.get('paper_edge_pixels'):
        return tr('网点 · 白底边缘')
    if report and report.get('pale_rim_pixels'):
        return tr('网点 · 浅网点边缘')
    if report and report.get('surface_requested')==surfaces.GRID and report.get('white_pixels'):
        return tr('网点 · 白区已恢复')
    if report and report.get('surface_requested') in surfaces.INVERSE:
        if (report.get('surface_requested')==surfaces.GRID and report.get('segment_pixels')
                and report.get('phase_edge_pixels')):return tr('网点 · 自适应边缘采样')
        if report.get('phase_edge_pixels'):return tr('网点 · 同相位边缘')
        if report.get('segment_pixels'):return tr('网点 · 分段边缘')
        if report.get('white_pixels'):return tr('网点 · 白区已提亮')
        if report.get('surface_used')=='flat':return tr('未检出网点 · 平涂')
        if report['surface_requested'] in surfaces.LITE:return tr('网点 · 精简同相位')
        if report.get('phase_pixels'):return tr('网点 · 自适应同相位')
        return tr('网点 · 局部自适应')
    if report and report.get('surface_requested')==surfaces.PREVIOUS:
        return tr('2.5 网点') if report.get('surface_used')!='flat' else tr('2.5 平涂回退')
    if report and report.get('surface_requested')==surfaces.V24:
        return tr('2.4 网点') if report.get('surface_used')!='flat' else tr('2.4 平涂回退')
    if report and report.get('surface_requested')==surfaces.V23:
        return tr('2.3 网点') if report.get('surface_used')!='flat' else tr('2.3 平涂回退')
    if report and report.get('surface_requested')=='flat':
        return tr('平涂 · 反算') if kind=='uniform' else tr('平涂 · 分区')
    if report and report.get('screen_route'):
        return {'5.5':tr('优选 · 5.5 网点'),'2.2':tr('优选 · 2.2 网点'),'flat':tr('优选 · 平涂')}[report['screen_route']]
    if report and report.get('surface_used')=='adaptive':
        return tr('反算 + 自适应网点') if kind=='uniform' else tr('分区 + 自适应网点')
    if kind=='uniform':
        return tr('等透明度反算') if not report or not report.get('period_px') else tr('反算 + 网点滤波')
    if method!='local':return tr('旧版分区') if method in METHODS else tr('混合分区')
    if report is None or 'neural_pixels' in report:return METHODS['local']
    if report.get('algorithm')=='halftone':return tr('网点恢复')
    if report.get('algorithm')=='tone':return tr('基础反算')
    return tr('分区恢复')
