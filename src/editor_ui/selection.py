"""Selection rows and status text, independent of rendering and mouse gestures."""
import algorithms
import surfaces
from region_model import available
from ui_locale import tr
from .theme import MINT, WARN


class SelectionSummary:
    def rebuild(self):
        self.list.delete(0,'end')
        self.heading.config(text=tr('选区   {0}', f'{len(self.regions)}'))
        n=len(available(self.withheld,self.regions))
        if n:
            self.held_button.configure(text=tr('  查看待定框  {0}   ·   未参与修复  ›', f'{n}'))
            self.held_button.pack(fill='x',pady=(0,5))
        else:
            self.held_button.pack_forget()
        if self.im:
            self.list.insert('end',tr('  整页'))
        for i,r in enumerate(self.regions):
            origin={'flat':tr('浅底补检'),'manual':tr('手绘'),'edited':tr('已调整'),'snapped':tr('已贴合')}.get(r.origin,tr('自动'))
            if r.origin=='adaptive':origin=tr('暗部补检')
            elif r.origin=='tone_band':origin=tr('补检·复核')
            elif r.score is not None and r.score<.80:origin=tr('优先复核')
            if r.vertices:origin=tr('独立双框') if r.independent else tr('多边形')
            suffix=tr('{0} 个顶点', f'{len(r.vertices)}') if r.vertices else f'{r.w:.0f} × {r.h:.0f}'
            if r.inner_vertices:origin,suffix=tr('双多边形'),tr('内 {0} · 外 {1}', f'{len(r.inner_vertices)}', f'{len(r.vertices)}')
            custom=algorithms.override(r,self.surface)
            # Put explicit overrides before variable-width geometry, even on small displays.
            if custom:
                label = f'  {i+1:02d}   {algorithms.choices()[custom]}  ·  {origin}   {suffix}'
            else:
                label = f'  {i+1:02d}    {origin}     {suffix}'
            self.list.insert('end', label)
            self.list.itemconfig(i+1,fg=WARN if origin in (tr('优先复核'),tr('暗部补检'),tr('补检·复核')) else MINT)
        self.select_ui()
        self.refresh()
        self.queue_live()

    def select_ui(self):
        self.sync_selection()
        self.controls()
        self.describe()

    def describe(self,override=None):
        r=override if override is not None else (self.regions[self.sel] if self.valid() else None)
        if r is None:
            self.readout.config(text=tr('请双击色块内部补框\n也可以按 N 手绘选区'))
            self.fine_hint.config(text=tr('按 A 自动选框，按 N 手绘'))
            self.alpha_text.config(text=tr('不透明度'))
            return
        actual=None
        if self.regions in self.results and self.valid():
            actual=self.results[self.regions][1][self.sel]
        requested=algorithms.effective(r,self.surface)
        hint=algorithms.choices()[requested]
        if actual and actual['opacity_used']==0:hint=tr('不透明度为零，保留原图')
        elif actual and requested==algorithms.FLAT and actual.get('flat_seam_pixels'):
            hint=tr('细窄边缘修正')+f" · {actual['flat_seam_pixels']:,} px"
        elif actual and requested==algorithms.FLAT and (actual.get('flat_smooth_pixels') or actual.get('flat_paper_pixels')):
            hint=tr('底色 {0} px · 白底 {1} px',actual.get('flat_smooth_pixels',0),actual.get('flat_paper_pixels',0))
        elif actual and actual.get('edge_clean_pixels'):
            hint=tr('边缘净化 · 已调整 {0} 个像素', f"{actual['edge_clean_pixels']}")
        elif r.override is not None:hint=tr('反算 · 手动不透明度')
        else:hint+=tr(' · 自动估计不透明度')
        if self.mode=='edit' and self.target=='inner':hint=tr('内框 · 双击加点，右键删点') if r.inner_vertices else tr('内框 · 双击绿线加点，拖角点缩放')
        elif self.mode=='edit' and self.target=='outer':hint=tr('外框 · 双击边线加点，右键删点')
        if requested==algorithms.GRID:
            if actual is None:hint=tr('网点 · 局部自适应')
            elif actual['opacity_used']==0:hint=tr('不透明度为零，保留原图')
            elif actual.get('phase_signed_windows'):
                hint=tr('同相位边缘 · 提亮 {0} px · 压暗 {1} px',actual.get('phase_edge_up',0),actual.get('phase_edge_down',0))
            elif actual.get('line_pixels'):
                hint=tr('单向线纹 · {0} px · 调整 {1} 像素', f"{actual['line_period_px']:.3f}",actual['line_pixels'])
            elif actual.get('dark_rim_pixels'):
                hint=tr('未检出网点 · 局部深色边缘 {0} 像素' if actual['surface_used']=='flat'
                        else '局部深色边缘 {0} 像素',f"{actual['dark_rim_pixels']:,}")
            elif actual.get('balance_pixels'):
                hint=tr('双向边缘 · 提亮 {0} · 压暗 {1}',actual['balance_up'],actual['balance_down'])
            elif actual.get('tone_rim_pixels') and actual.get('surface_used')=='flat':
                hint=tr('未检出网点 · 亮度边缘 {0} 像素',f"{actual['tone_rim_pixels']:,}")
            elif actual.get('micro_phase_pixels'):
                hint=tr('极小窄框 · {0} px · {1} 像素',f"{actual['period_px']:.3f}",f"{actual['micro_phase_pixels']:,}")
            elif actual.get('phase_gap_pixels'):
                hint=tr('局部复测 · {0}/{1} 区 · 补滤 {2} 像素',actual['phase_gap_regions'],
                        actual['phase_gap_candidates'],f"{actual['phase_gap_pixels']:,}")
            elif actual.get('secondary_phase_pixels'):
                periods=' / '.join(f'{p:.3f}' for p in actual['screen_local_periods'])
                hint=tr('分区 {0} px · 局部 {1} 像素',periods,f"{actual['secondary_phase_pixels']:,}")
            elif actual.get('strip_phase_sections') and actual.get('phase_pixels'):
                hint=tr('超窄框 · {0}/2 段 · {1} 像素',sum(actual['strip_phase_sections']),f"{actual['phase_pixels']:,}")
            elif actual.get('small_grid_votes'):
                hint=tr('小框复核 · {0} px · {1} 像素',f"{actual['period_px']:.3f}",f"{actual['phase_pixels']:,}")
            elif actual.get('weak_local_votes'):
                hint=tr('弱网点复核 · {0} px · {1} 像素',f"{actual['period_px']:.3f}",f"{actual['phase_pixels']:,}")
            elif actual.get('phase_match_period_px'):
                hint=tr('内外验证 {0} px · 调整 {1} 像素',f"{actual['period_px']:.3f}",f"{actual['phase_pixels']:,}")
            elif actual.get('narrow_tone'):
                hint=tr('窄框测光 · 白底 {0} 像素',actual.get('fallback_white_pixels',0))
            elif actual.get('fallback_pixels'):
                hint=tr('边缘 {0} · 白底 {1} · 散点 {2} 像素',actual['fallback_edge_pixels'],
                        actual['fallback_white_pixels'],actual['fallback_speck_pixels'])
            elif actual.get('verified_rim_sides'):
                hint=tr('窄边复查 · {0} 条边 · {1} 像素',actual['verified_rim_sides'],actual['narrow_edge_pixels'])
            elif actual.get('local_band_pixels'):
                hint=tr('局部暗边 · {0} 条边 · {1} 像素',len(actual['local_band_sides']),f"{actual['local_band_pixels']:,}")
            elif len(actual.get('strip_edge_sides',()))==1:
                hint=tr('窄框 · 单边 {0} · 网点 {1} 像素', f"{actual.get('paired_rim_pixels',0):,}", f"{actual.get('strip_phase_pixels',0):,}")
            elif actual.get('paired_rim_pixels') or actual.get('strip_phase_pixels'):
                hint=tr('窄框 · 边缘 {0} · 网点 {1} 像素', f"{actual.get('paired_rim_pixels',0):,}", f"{actual.get('strip_phase_pixels',0):,}")
            elif actual.get('near_corner_pixels'):
                hint=tr('角部白底 · 修正 {0} 像素', f"{actual['near_corner_pixels']:,}")
            elif actual.get('paper_halo_pixels'):
                hint=tr('白底灰边 · 修正 {0} 像素', f"{actual['paper_halo_pixels']:,}")
            elif actual.get('side_paper_pixels'):
                hint=tr('局部白底 · 修正 {0} 像素', f"{actual['side_paper_pixels']:,}")
            elif actual.get('corner_paper_pixels') and actual.get('phase_regular_pixels') and 'phase_regular_agreement' in actual:
                hint=tr('角部白底 {0} · 自适应同相位', f"{actual['corner_paper_pixels']:,}")
            elif actual.get('corner_paper_pixels'):
                hint=tr('角部白底 · 修正 {0} 像素', f"{actual['corner_paper_pixels']:,}")
            elif actual.get('phase_regular_pixels') and 'phase_regular_agreement' in actual:
                hint=tr('自适应同相位滤波')
            elif actual.get('near_phase_samples') and actual.get('phase_regular_pixels'):
                hint=tr('近邻同相位 · 修正 {0} 像素', f"{actual['phase_regular_pixels']:,}")
            elif actual.get('paper_edge_pixels'):
                hint=tr('白底边缘 · 修正 {0} 像素', f"{actual['paper_edge_pixels']:,}")
            elif actual.get('gradient_edge_pixels'):
                hint=tr('渐变网点边缘 · 修正 {0} 像素', f"{actual['gradient_edge_pixels']:,}")
            elif actual.get('narrow_edge_pixels'):
                hint=tr('同相位边缘 · 窄暗带 {0} 像素', f"{actual['narrow_edge_pixels']:,}")
            elif actual.get('pale_rim_pixels'):
                hint=tr('浅网点边缘 · {0} 像素', f"{actual['pale_rim_pixels']:,}")
            elif actual.get('white_pixels') and requested==surfaces.GRID:
                label=tr('白区降噪') if actual.get('noisy_white_pixels') else tr('白区提亮')
                hint=tr('{0} · 调整 {1} 个像素', f'{label}', f"{actual['white_pixels']:,}")
            elif (requested==surfaces.GRID and actual.get('phase_edge_pixels')
                  and actual.get('segment_pixels')):
                hint=tr('分段 {0} · 同相位 {1} 像素', f"{actual['segment_pixels']:,}", f"{actual['phase_edge_pixels']:,}")
            elif actual.get('phase_edge_pixels'):
                hint=tr('同相位边缘 · 追加修正 {0} 个像素', f"{actual['phase_edge_pixels']:,}")
            elif actual.get('segment_pixels'):
                hint=tr('分段边缘 · 已调整 {0} 个像素', f"{actual['segment_pixels']:,}")
            elif actual.get('white_pixels'):
                hint=tr('白区已提亮 · 平均 +{0} 灰度', f"{actual['white_mean_lift']:.1f}")
            elif actual.get('period_fallback'):hint=tr('未检出稳定网点，回退平涂')
            elif len(actual.get('screen_local_periods',()))>1:hint=tr('局部周期 ')+ ' / '.join(f'{p:.2f}' for p in actual['screen_local_periods'])+' px'
            elif actual.get('screen_route')=='local':hint=tr('局部网点 · 其余区域保留平涂')
            elif actual.get('period_px'):
                hint=tr('网点 · 实测 {0} px', f"{actual['period_px']:.3f}")
                if actual.get('inverse_sides'):
                    hint=tr('{0} px · 精细反算 {1} 条边', f"{actual['period_px']:.3f}", f"{actual['inverse_sides']}")
                elif actual.get('tone_clip_pixels') or actual.get('tone_rim_pixels'):
                    hint=tr('{0} px · 标准边缘', f"{actual['period_px']:.3f}")
        if actual and actual.get('algorithm')=='simple':hint=tr('超大框 · 分块反算，不增强网点')
        if r.color_page:
            hint=tr('彩色 · 自动估计墨色和透明度')
            if actual:
                p=actual.get('period_px')
                if actual.get('color_skip')=='large':hint=tr('选区过大，请拆成小框')
                elif actual.get('color_skip'):hint=tr('参考不足，请手动调不透明度')
                elif not actual.get('opacity_used'):hint=tr('不透明度为零，保留原图')
                elif actual.get('color_small'):hint=tr('彩色 · 小框联合测光')
                elif actual.get('color_local_samples'):
                    hint=tr('彩色 · 局部校色 + 网纹保留' if p and (actual.get('color_seam') or actual.get('color_ringing')) else '彩色 · 局部色差校准')
                elif not actual.get('color_toned'):hint=tr('彩色 · 局部 RGB 反算')
                else:hint=tr('彩色 · 网点 {0} px', f'{p:.3f}') if p else tr('彩色 · 渐变与线稿')
        elif actual and actual.get('phase_local_pixels'):
            hint=tr('局部同相位 · {0} px · {1} 像素',f"{actual['phase_local_period']:.3f}",f"{actual['phase_local_pixels']:,}")
        elif actual and actual.get('small_tone'):
            hint=tr('黑白 · 小框联合测光')
        if len(self.selected_indices())>1:
            hint=tr('已选 {0} 个框 · 主框 {1}',len(self.selected_indices()),f'{self.sel+1:02d}')
        self.fine_hint.config(text=hint)
        op=r.override
        value=op if op is not None else (actual['opacity_used'] if actual else r.estimate if r.estimate is not None else .48)
        screen=''
        if actual:
            p=actual['period_px']
            screen=tr('网点 {0} px', f'{p}') if p else tr('分块') if actual['algorithm']=='simple' else tr('平涂')
            if r.color_page:screen=tr('彩色 {0} px', f'{p:.3f}') if p else tr('彩色')
            if actual.get('surface_used') in surfaces.INVERSE:
                periods=actual.get('screen_local_periods',())
                screen=tr('{0} 组网纹', f'{len(periods)}') if len(periods)>1 else tr('网点 {0} px', f'{p:.3f}') if p else tr('局部网点')
            if actual.get('screen_route')=='5.5':screen=f'5.5 · {p} px'
        elif r.score is not None:screen=tr('评分 {0}', f'{r.score * 100:.1f}')
        self.readout.config(text=self.layer_readout(r,screen))
        mode=tr('手动') if op is not None else (tr('自动') if actual else tr('预估'))
        label=tr('不透明度  {0}%  {1}', f'{value * 100:.1f}', f'{mode}')
        if self.mixed_opacity():label=tr('不透明度 · 多种设置')
        elif op is None and len(self.selected_indices())>1:label=tr('不透明度 · 逐框自动')
        self.alpha_text.config(text=label)
        self.silent=True
        self.display_alpha=round(value*100,1)
        self.alpha.set(self.display_alpha)
        self.silent=False
