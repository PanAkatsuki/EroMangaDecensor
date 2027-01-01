"""Synthetic audit decisions, ownership, clickable history and compact layouts."""
import string
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from diagnostic_words import WORDS, note
import halftone_steps as steps
import pixel_inspector as ui
import pixel_trace
import texture_commit
import ui_locale


def deferred():
    """The real solver can reject an edit for both reasons at once."""
    t=pixel_trace.Audit(0)
    t.shape=(1,4)
    t.region=np.s_[0:1,0:4]
    t.map_patch(t.region,np.s_[:,:])
    t.tracking=True
    t.start_phase(t.shape)
    base=np.full(t.shape,90.,dtype='f')
    fixed=base.copy()
    fixed[0,:2]+=1.
    pos=(np.zeros(4,int),np.arange(4))
    frame=SimpleNamespace(report={},gap_updates=[],
                          interior_updates=[(pos,np.ones(4)),(pos,np.array([1.,-1.,-1.,1.]))])
    token=pixel_trace.current.set(t)
    try:
        result=texture_commit.commit(frame,base,fixed)
    finally:
        pixel_trace.current.reset(token)
    assert result.tolist()==[[91.,91.,90.,91.]]
    assert t.deferred.tolist()==[[1,3,2,0]]
    assert frame.report['phase_protected_pixels']==3
    assert frame.report['phase_conflict_pixels']==2


def sample():
    t=pixel_trace.Audit(0)
    t.configure('grid')
    t.left=t.top=0
    t.shape=(5,6)
    t.region=np.s_[0:5,0:6]
    t.original=np.full((*t.shape,3),90,'uint8')
    t.gray=t.original[:,:,0].copy()
    t.tone=t.gray.copy()
    t.prior=np.zeros(t.shape,'f')
    t.prior[0,4]=.6
    t.written=np.full(t.shape,.6,'f')
    weights=t.written.copy()
    weights[0,3]=.8
    t.facts.update(short=12.,long=45.,manual=False,has_grid=True,grid_period=3.,
                   custom=False,detector=False,tiled=False,samples=40,weak=False,
                   near=0,prior=.5,raw_prior=.5,fits=1)
    t.report=dict(opacity_used=.5,period_px=3.,grid_source='verified',
                  phase_protected_pixels=2,phase_conflict_pixels=1,phase_predict_pixels=23)
    t.map_patch(t.region,np.s_[2:7,1:7])
    patch_image=np.full((9,8),90,'uint8')
    t.record('meter')
    patch_image[2,1:6]=96
    t.record('inverse',patch_image)
    patch_image[2,1:3]=98
    t.record('phase',patch_image)
    patch_image[2,1]=90
    t.record('phase_commit',patch_image)
    keep=np.zeros_like(patch_image,bool)
    conflict=keep.copy()
    keep[2,2:6]=True
    conflict[2,3]=True
    t.defer_phase(keep,conflict)
    t.finish(np.repeat(t.tone[...,None],3,axis=2),weights)
    return t


def counts(t):
    assert t.pixel_steps((0,0))==['inverse','phase','phase_commit']
    assert t.pixel_steps((1,0))==['inverse','phase']
    assert t.pixel_steps((3,0))==t.pixel_steps((4,0))==[]
    assert t.later=={'inverse':2,'phase':1,'phase_commit':0}
    assert t.facts['touched']==3 and t.facts['revisited']==2 and t.count('final')==2
    assert t.facts['replaced']==1 and t.replaced[0,3] and not t.replaced[0,4]
    assert t.deferred[0].tolist()==[0,1,3,0,0,0]
    assert note('opposed','1') in steps.details(t,'texture')[2]
    assert note('prediction','23') in steps.details(t,'phase')[2]
    assert note('overlap','1') in steps.details(t,'final')[2]
    assert note('revisited','2') in steps.details(t,'inverse')[2]
    assert note('grid_verified') in steps.details(t,'rim')[2]
    with patch.dict(t.report,opacity_used=.92):
        assert note('border_limit','92.00%') in steps.details(t,'border')[2]


def flat_decisions():
    """A later box wins one edit. Two retained edits undo an earlier step."""
    t=pixel_trace.Audit(0)
    t.configure('flat')
    t.left=t.top=0
    assert tuple(t.groups)==('metering','flat_analysis','base','rim','flat_fill','finish')
    assert t.groups['flat_analysis']==('flat_lines','flat_optics')
    assert t.groups['base']==('inverse','polygon','border','flat_profile','flat_transfer','flat_nominal')
    assert t.groups['metering'][-2:]==('flat_meter','flat_feedback')
    assert t.groups['rim'][-5:]==('flat_compact','flat_continuity','flat_guided','flat_resolve','flat_balance')
    assert t.groups['flat_fill']==('flat_gradient','flat_smooth','flat_paper')
    assert t.groups['finish']==('flat_quality','chroma')
    t.shape=(1,6)
    t.region=np.s_[0:1,0:6]
    t.original=np.full((*t.shape,3),100,'uint8')
    t.gray=t.original[:,:,0].copy()
    t.tone=t.gray.copy()
    t.prior=np.zeros(t.shape,'f')
    t.written=np.full(t.shape,.5,'f')
    weights=t.written.copy()
    weights[0,2]=.75
    t.map_patch(t.region,np.s_[:,:])
    t.report=dict(opacity_used=.55,flat_meter_before=.53,flat_meter_after=.55,
                  flat_meter_peers=0,flat_meter_reason='local',flat_meter_segments=14,
                  flat_meter_inliers=12,flat_meter_sides=3,flat_meter_local=.55,
                  flat_feedback_reason='clean',flat_feedback_before=.55,flat_feedback_after=.55,
                  flat_meter_spread=.006,flat_optics_accepted=7,flat_optics_checked=10,
                  flat_compact_checked=4,flat_compact_accepted=2,
                  flat_compact_pixels=2,flat_compact_guarded=11,
                  flat_gradient_samples=8,flat_gradient_wide_samples=2,
                  flat_noise_local_pixels=5,flat_paper_guard_pixels=4,
                  flat_resolve_pixels=3,flat_resolve_ink=1,flat_resolve_rejected=2,
                  flat_continuity_pixels=3,flat_continuity_up=2,flat_continuity_down=1,
                  flat_continuity_checked=4,flat_continuity_reviewed=2,flat_continuity_sides=[0,3],
                  flat_guided_checked=8,flat_guided_accepted=2,flat_guided_relaxed=1,flat_guided_sides=[0],
                  flat_guided_pixels=3,flat_guided_up=1,flat_guided_down=2)
    t.record('flat_meter')
    t.record('flat_feedback')
    t.record('inverse',t.gray)
    t.record('flat_lines')
    t.record('flat_optics')
    t.record('flat_profile',t.gray)
    t.record('flat_seam',t.gray)
    t.record('flat_compact',np.array([[100,100,108,100,106,100]]))
    for name in ('flat_gradient','flat_smooth','flat_paper'):
        t.record(name,t.gray)
    t.record('flat_local',np.array([[94,101,105,100,100,100]]))
    t.record('flat_resolve',t.gray)
    t.record('flat_continuity',np.array([[100,100,103,104,100,96]]))
    t.record('flat_guided',np.array([[100,100,100,101,100,99]]))
    t.finish(t.original,weights)

    def stats(key):
        assert steps.word(key)
        gate,method,info=steps.details(t,key)
        assert gate and method and info
        return info

    tr=ui_locale.tr
    assert steps.status(t,'flat_feedback')=='analysis' and np.array_equal(*t.pair('flat_feedback'))
    assert steps.word('flat_feedback')==tr('测光反馈校准')
    assert t.history[:3]==['flat_meter','flat_feedback','inverse']
    assert tr('无需校准，保留原值。') in stats('flat_feedback')
    with patch.dict(t.report,opacity_used=.537,flat_feedback_reason='adjusted',flat_feedback_after=.537,
                    flat_feedback_candidates=6,flat_feedback_peers=2,flat_feedback_windows=8,
                    flat_feedback_sides=[0,3],flat_feedback_spread=.0035,
                    flat_feedback_error_before=7.5,flat_feedback_error_after=2.25,
                    flat_feedback_clip_before=26,flat_feedback_clip_after=0,flat_feedback_ink=9):
        info=stats('flat_feedback')
        assert tr('测光反馈校准') in stats('metering')
        assert '55.00% → 53.70%' in info and '55.00% → 53.70%' in stats('metering')
        assert tr('本框多段测光一致，使用局部校准值反算。') not in stats('flat_meter')
        assert tr('亮度达到 255 的样本 {0} → {1}',26,0) in info
        assert tr('绝对误差 {0} → {1} 灰度级','7.50','2.25') in info
        assert tr('不可靠样本 {0}',9) in info and tr('参考边序号 {0}','1, 4') in info
        assert tr('中位绝对偏差 {0} 个百分点','0.35') in info
        assert tr('局部窗口 {0}',8) in info and tr('候选数 {0}',6) in info
        assert steps.word('refs',2) in info
    for reason,desc in (('clean','无需校准，保留原值。'),('step','可能存在真实的明暗分界，保留原值。'),
                        ('weak','可靠样本不足，保留原值。'),('conflict','局部验证结果不一致，保留原值。')):
        with patch.dict(t.report,clear=True,opacity_used=.55,flat_feedback_reason=reason):
            assert tr(desc) in stats('flat_feedback')
    with patch.dict(t.report,flat_feedback_before=.90,flat_feedback_after=.90,flat_feedback_reason='weak'):
        assert tr('超出不透明度范围') in stats('flat_feedback')
    with patch.object(t,'history',['flat_meter']),patch.object(t,'checks',{'flat_meter'}),\
            patch.dict(t.facts,manual=True):
        assert stats('flat_feedback')==steps.word('off')+' · '+steps.word('manual')
    for key in ('metering','flat_meter'):
        info=stats(key)
        assert '12/14' in info and '53.00% → 55.00%' in info
        assert tr('局部不透明度 {0}','55.00%') in info
        assert tr('中位绝对偏差 {0} 个百分点','0.60') in info
        assert tr('本框多段测光一致，使用局部校准值反算。') in info
    assert tr('其中通过双侧验证的宽条带 {0} 条',2) in stats('flat_gradient')
    assert tr('噪声明显偏离整框估计的内部样本 {0} px',5) in stats('flat_smooth')
    assert tr('保留浅灰 {0} px',4) in stats('flat_paper')
    assert steps.status(t,'flat_optics')=='analysis'
    assert np.array_equal(*t.pair('flat_optics'))
    for key in ('flat_analysis','flat_optics'):
        assert tr('透过率拟合通过 {0}/{1} 个窗口',7,10) in stats(key)
    assert t.pixel_steps((4,0))==['flat_compact','flat_gradient']
    assert steps.status(t,'flat_compact')=='changed'
    assert steps.word('flat_compact')==tr('自适应轮廓边缘修正')
    assert steps.word('flat_continuity')==tr('自适应边缘连续性修正')
    assert steps.word('flat_guided')==tr('单侧引导双向修正')
    assert t.pixel_steps((3,0))==['flat_continuity','flat_guided']
    assert t.history.index('flat_continuity')==t.history.index('flat_resolve')+1
    assert t.history[-1]=='flat_guided'
    visible,prior=stats('flat_guided').split(tr('以下为合成前统计'))
    assert visible.startswith(steps.word('applied',2))
    assert tr('采用局部窗口 {0}/{1}',2,8) in visible
    assert tr('其中放宽底色偏差上限后采用 {0} 个窗口',1) in visible
    assert tr('提亮 {0} px · 压暗 {1} px',1,1) in visible
    assert tr('提亮 {0} px · 压暗 {1} px',1,2) in prior
    assert tr('修正边序号 {0}','1') in prior
    before,after=t.pair('flat_guided')
    assert before[0,3,0]==104 and after[0,3,0]==101
    assert before[0,5,0]==96 and after[0,5,0]==99
    visible,prior=stats('flat_continuity').split(tr('以下为合成前统计'))
    assert visible.startswith(steps.word('applied',2))
    assert tr('提亮 {0} px · 压暗 {1} px',1,1) in visible
    assert tr('检查 {0} px · 仅复核已修正像素 {1} px',4,2) in visible
    assert tr('提亮 {0} px · 压暗 {1} px',2,1) in prior
    assert tr('修正边序号 {0}','1, 4') in prior
    tiers=tr('合成前写入 · 双侧 {0} px · 框外为主 {1} px · 框内为主 {2} px',0,2,1)
    fit=tr('底色拟合 · 已测误差 {0} 个窗口 · 放宽上限后通过 {1} 个 · 其中 {2} 个产生修正候选',15,4,1)
    with patch.dict(t.report,flat_continuity_dual=0,flat_continuity_outer=2,
                    flat_fit_checked=15,flat_fit_relaxed=4):
        assert tiers not in stats('flat_continuity') and fit not in stats('flat_compact')
        with patch.dict(t.report,flat_continuity_inner=1,flat_fit_accepted=1):
            assert tiers in stats('flat_continuity').split(tr('以下为合成前统计'))[1]
            assert tiers not in stats('flat_guided')
            assert fit in stats('flat_compact')
            assert tiers not in stats('flat_compact') and fit not in stats('flat_continuity')
    with patch.dict(t.layers,flat_continuity=None,flat_guided=None),patch.object(t,'history',['flat_lines']):
        for opacity in (.1,.9):
            with patch.dict(t.report,opacity_used=opacity):
                for key in ('flat_continuity','flat_guided'):
                    assert tr('不透明度为 {0}，轮廓修正要求高于 10% 且低于 90%。',f'{opacity:.2%}') in stats(key)
    for key in ('rim','flat_compact'):
        assert tr('轮廓修正采用 {0}/{1} 条边',2,4) in stats(key)
        assert tr('采用局部窗口 {0}/{1}',0,0) not in stats(key)
        with patch.dict(t.report,flat_compact_windows=19):
            assert tr('采用局部窗口 {0}/{1}',0,19) not in stats(key)
            with patch.dict(t.report,flat_compact_hits=3):
                assert tr('采用局部窗口 {0}/{1}',3,19) in stats(key)
    compact=stats('flat_compact')
    assert compact.startswith(steps.word('applied',1))
    assert tr('避开线稿 {0} px',11) in compact
    assert steps.word('applied',2) in compact.split(tr('以下为合成前统计'))[1]
    with patch.dict(t.layers,flat_compact=None),patch.dict(t.report,flat_compact_pixels=0):
        for checked,accepted,reason in (
            (4,2,'已确认暗边，保护线稿后没有可见改动。'),
            (4,0,'未确认沿边连续的暗线。'),
            (0,0,'没有可供检查的轮廓边缘。')):
            with patch.dict(t.report,flat_compact_checked=checked,flat_compact_accepted=accepted):
                assert tr(reason) in stats('flat_compact')
        with patch.dict(t.report,flat_compact_windows=13,flat_compact_hits=0,flat_compact_accepted=0):
            assert tr('采用局部窗口 {0}/{1}',0,13) in stats('flat_compact')
            assert tr('未确认沿边连续的暗线。') in stats('flat_compact')
        with patch.object(t,'history',['flat_lines']):
            assert tr('没有可供检查的轮廓边缘。') in stats('flat_compact')
            for opacity in (.1,.9):
                with patch.dict(t.report,opacity_used=opacity):
                    assert tr('不透明度为 {0}，轮廓修正要求高于 10% 且低于 90%。',f'{opacity:.2%}') in stats('flat_compact')
        with patch.object(t,'history',[]):
            assert stats('flat_compact').split(' · ')[0]==steps.word('off')
            assert tr('没有可供检查的轮廓边缘。') not in stats('flat_compact')
    assert steps.status(t,'flat_resolve')=='changed'
    assert t.pixel_steps((0,0))==['flat_local','flat_resolve'] and not t.pixel_steps((2,0))
    # The two local writes undo each other inside the unified edge group.
    assert set(t.layers['rim'].indices)=={3,4,5}
    assert note('revisited','2') in stats('flat_local')
    resolved=stats('flat_resolve')
    assert resolved.startswith(steps.word('applied',2))
    assert tr('提亮 {0} px · 压暗 {1} px',1,1) in resolved
    prior=resolved.split(tr('以下为合成前统计'))[1]
    assert steps.word('applied',3) in prior
    assert tr('其中线稿 {0} px',1) in prior and tr('未采纳 {0} px',2) in prior
    with patch.dict(t.reasons,flat_optics='optics_short',flat_resolve='optics_clean'):
        assert steps.word('optics_short') not in stats('flat_optics')
        assert steps.word('optics_clean') not in stats('flat_resolve')
    with patch.dict(t.layers,flat_resolve=None),patch.dict(t.report,flat_optics_accepted=0,
            flat_resolve_pixels=0,flat_resolve_ink=0):
        assert steps.status(t,'flat_resolve')=='still'
        assert '0/10' in stats('flat_optics')
        for key in ('flat_optics','flat_resolve'):
            for reason in ('optics_short','optics_clean','optics_conflict'):
                with patch.dict(t.reasons,{key:reason}):
                    assert steps.word(reason) in stats(key)
    with patch.object(t,'history',[]),patch.dict(t.layers,flat_resolve=None),patch.object(t,'checks',set()):
        with patch.dict(t.report,opacity_used=.96):
            for key in ('flat_optics','flat_resolve'):
                assert stats(key)==steps.word('off')+' · '+note('flat_limit','96.00%')
    return t


def contour_details(root,win,t):
    from v2_steps import CONTOUR_REASONS,CONTINUITY_REASONS
    reasons=('independent','supported','compact','short','contrast','clean',
             'ambiguous','protected','handled','opacity')
    rows=[dict(side=i,a=[40.25,65.5],b=[45.75,65.25],pixels=int(i<2),
               confidence=.76 if i<2 else None,reason=reason)
          for i,reason in enumerate(reasons)]
    tr=ui_locale.tr
    decisions=('adapted','short','contrast','outside','inside','tiered',
               'clean','ambiguous','protected','handled','opacity')
    continuity=[dict(side=i,a=[40.5,65.25],b=[45.5,65.75],
                     pixels={0:1,3:2,4:3,5:4}.get(i,0),reason=reason)
                for i,reason in enumerate(decisions)]
    guided=[dict(side=i,a=[40.5,65.25],b=[45.5,65.75],pixels=3 if i==0 else 0,reason=reason)
            for i,reason in enumerate(('outside','short','contrast','clean','ambiguous','protected'))]
    with patch.dict(t.facts,flat_contour_sides=rows,flat_continuity_sides=continuity,flat_guided_sides=guided),\
            patch.object(t,'left',40),patch.object(t,'top',65):
        assert tr('在「自适应轮廓边缘修正」中查看逐边结果。') in steps.details(t,'rim')[2]
        win.pick('flat_compact')
        root.update()
        area=win.explanation
        detail=area.get('1.0','end')
        assert tr('逐边结果 · 仅统计本步合成前写入') in detail
        assert tr('置信度 {0}','76%') in detail and '(40.2, 65.5)' in detail
        assert len(win.edge_rows)==len(rows) and area.yview()[1]<1
        for i,(line,side) in enumerate(win.edge_rows.items()):
            label=area.get(f'{line}.0',f'{line}.end')
            assert label.startswith(f'#{i+1} ') and tr(CONTOUR_REASONS[reasons[i]]) in label
            assert ('1 px' if side['pixels'] else tr('本步跳过')) in label
        for line in (min(win.edge_rows),max(win.edge_rows)):
            area.see(f'{line}.0')
            root.update()
            x,y,w,h=area.bbox(f'{line}.0')
            area.event_generate('<Motion>',x=x+w//2,y=y+h//2)
            root.update()
            marks=win.canvas.find_withtag('edge_focus')
            assert len(marks)==2
            ends=win.pan+np.array([[.25,.5],[5.75,.25]])*win.scale
            np.testing.assert_allclose(win.canvas.coords(marks[0]),ends.ravel())
            area.event_generate('<Leave>')
            root.update()
            assert not win.canvas.find_withtag('edge_focus')
        with patch.dict(t.report,flat_compact_pixels=0),patch.dict(t.layers,flat_compact=None):
            assert tr('未确认沿边连续的暗线。') not in steps.details(t,'flat_compact')[2]
        assert tr('在「自适应边缘连续性修正」中查看逐边结果。') in steps.details(t,'rim')[2]
        win.pick('flat_continuity')
        root.update()
        assert tr('合成前写入 · 双侧 {0} px · 框外为主 {1} px · 框内为主 {2} px',
                  2,4,4) in area.get('1.0','end')
        assert win.rows.index('flat_continuity')==win.rows.index('flat_compact')+1
        assert win.views['weights']['state']=='normal'
        assert list(win.edge_rows.values())==continuity
        for line,side in win.edge_rows.items():
            label=area.get(f'{line}.0',f'{line}.end')
            assert tr(CONTINUITY_REASONS[side['reason']]) in label
        line=max(win.edge_rows)
        area.see(f'{line}.0')
        root.update()
        x,y,w,h=area.bbox(f'{line}.0')
        area.event_generate('<Motion>',x=x+w//2,y=y+h//2)
        root.update()
        marks=win.canvas.find_withtag('edge_focus')
        assert len(marks)==2
        ends=win.pan+np.array([[.5,.25],[5.5,.75]])*win.scale
        np.testing.assert_allclose(win.canvas.coords(marks[0]),ends.ravel())
        assert tr('在「单侧引导双向修正」中查看逐边结果。') in steps.details(t,'rim')[2]
        win.pick('flat_guided')
        root.update()
        assert win.rows.index('flat_guided')==win.rows.index('flat_continuity')+1
        assert win.views['weights']['state']=='normal'
        assert list(win.edge_rows.values())==guided
        for line,side in win.edge_rows.items():
            assert tr(CONTINUITY_REASONS[side['reason']]) in area.get(f'{line}.0',f'{line}.end')
        win.pick('flat_compact')
        assert list(win.edge_rows.values())==rows
    win.pick('flat_compact')
    assert not win.edge_rows and not win.canvas.find_withtag('edge_focus')


def gui(root,t):
    editor=SimpleNamespace(root=root,im=None,valid=lambda:False,regions=(),sel=-1,
                           surface='flat',block_type='uniform',clean_strength=0,
                           active_pipeline=lambda:None)
    win=ui.Inspector(editor,'Microsoft YaHei UI')
    win.win.attributes('-alpha',0.)
    try:
        win.win.geometry('800x520')
        root.update()
        win.apply(t)
        root.update()
        win.lock((0,0))
        root.update()
        log=win.history.get('1.0','end')
        assert log.count(note('last'))==1 and log.count(note('again'))==2
        assert note('same') in log
        for button in (*win.filters.values(),*win.views.values(),*win.tabs.values(),
                       win.unpin,win.forward,win.backward):
            assert button.winfo_ismapped() and button.winfo_width()>=button.winfo_reqwidth(),button['text']
        assert win.canvas.winfo_height()>60
        win.filters['point'].invoke()
        root.update()
        assert win.rows==t.pixel_steps((0,0)) and win.layout=='timeline'
        win.pick('phase')
        root.update()
        first=win.history.tag_ranges('jump:inverse')[0]
        win.history.see(first)
        root.update()
        x,y,width,height=win.history.bbox(first)
        for event in ('<Motion>','<Button-1>','<ButtonRelease-1>'):
            win.history.event_generate(event,x=x+width//2,y=y+height//2)
            root.update()
        assert win.selected=='inverse' and win.tab=='rules'
        win.lock((2,0))
        assert win.rows==['inverse']
        log=win.history.get('1.0','end')
        assert note('kept') in log and note('conflict') in log
        win.lock((3,0))
        assert note('lost') in win.history.get('1.0','end')
        assert win.filter=='all' and win.filters['point']['state']=='disabled'
        win.unpin.invoke()
        assert win.pin is None and win.tab=='rules'
        win.pick('strip')
        assert steps.word('when') in win.status and win.image is None
        rows=int(win.history['height'])
        win.win.geometry('1240x800')
        root.update()
        assert int(win.history['height'])>rows
        assert win.left.winfo_width()>290
        flat=flat_decisions()
        flat.report.update(flat_compact_windows=16,flat_compact_hits=5,
                           flat_fit_checked=13,flat_fit_relaxed=2,flat_fit_accepted=1,
                           flat_continuity_checked=12,flat_continuity_pixels=10,flat_continuity_up=7,flat_continuity_down=3,
                           flat_continuity_dual=2,flat_continuity_outer=4,flat_continuity_inner=4,
                           flat_continuity_sides=[0,3,4,5])
        win.apply(flat)
        win.set_layout('stage_view')
        win.pick('flat_feedback')
        assert 'flat_feedback' in win.rows and '55.00%' in win.explanation.get('1.0','end')
        assert win.views['weights']['state']=='disabled'
        win.pick('flat_optics')
        assert 'flat_optics' in win.rows and '7/10' in win.explanation.get('1.0','end')
        assert win.views['weights']['state']=='disabled'
        win.pick('flat_compact')
        detail=win.explanation.get('1.0','end')
        assert 'flat_compact' in win.rows and '2/4' in detail and '5/16' in detail
        assert win.views['weights']['state']=='normal'
        contour_details(root,win,flat)
        win.pick('flat_resolve')
        assert 'flat_resolve' in win.rows and win.views['weights']['state']=='normal'
        win.lock((0,0))
        win.filters['point'].invoke()
        assert win.rows==['flat_local','flat_resolve']
        assert steps.word('flat_resolve') in win.history.get('1.0','end')
    finally:
        win.close()


def page_methods(root):
    import algorithms
    from region_model import Region
    from typebar import AlgorithmBar
    bar = AlgorithmBar(root, lambda key: None)
    bar.pack(fill='x')
    try:
        box = Region(40, 40, 52, 16)
        boxes = (box, box, algorithms.set_override(box, algorithms.FLAT),
                 algorithms.set_override(box, algorithms.COLOR))
        bar.sync(algorithms.GRID)
        bar.show_page(boxes, algorithms.GRID)
        for width in (850, 1440):
            root.geometry(f'{width}x580')
            root.update()
            assert bar.summary.winfo_ismapped()
            assert bar.summary.winfo_width() >= bar.summary.winfo_reqwidth()
            for k, name in algorithms.choices().items():
                assert f'{name} {2 if k == algorithms.GRID else 1}' in bar.summary['text']
        bar.show_page([], algorithms.FLAT)
        root.update()
        assert not bar.summary.winfo_ismapped()
    finally:
        bar.destroy()


if __name__=='__main__':
    deferred()
    fields=lambda s:sorted(v for _,v,_,_ in string.Formatter().parse(s) if v is not None)
    for zh,en,ja in WORDS.values():
        assert fields(zh)==fields(en)==fields(ja)
    root=tk.Tk()
    root.attributes('-alpha',0.)
    errors=[]
    root.report_callback_exception=lambda *error:errors.append(error)
    try:
        for lang in ('zh','en','ja'):
            with patch.object(ui_locale,'LANG',lang):
                page_methods(root)
                t=sample()
                counts(t)
                gui(root,t)
                assert not errors,errors
    finally:
        root.destroy()
    print('Pixel timelines, overlap arbitration, deferred decisions and multilingual layouts OK')
