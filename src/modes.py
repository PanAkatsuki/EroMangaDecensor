from ui_locale import tr
import surfaces
METHODS={'local':tr('自适应 + 降噪'),'adaptive':tr('自适应'),'v13':'Decensor175 1.3','classic':'Decensor175 1.2'}



def preview_label(kind,method='local',report=None):
    # Keep old call signatures for imported annotations. Display only current algorithms.
    if report and report.get('algorithm')=='simple':return tr('分块反算')
    if report and report.get('phase_local_pixels'):
        return tr('网点 · 局部同相位')
    if report and report.get('phase_signed_windows'):
        return tr('网点 · 双向同相位')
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
        if report.get('phase_pixels'):return tr('网点 · 自适应同相位')
        return tr('网点')
    if report and report.get('algorithm')=='color':return tr('彩色')
    if report and report.get('period_px'):return tr('网点')
    return tr('平涂')
