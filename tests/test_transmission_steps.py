"""Separate initial and final per-side decisions, including overlapping boxes."""
from unittest.mock import patch

import numpy as np

import halftone_steps as steps
import pixel_trace
import ui_locale
import v2_steps
from ui_locale import tr


def check():
    t=pixel_trace.Audit(0)
    t.configure('grid')
    assert t.groups['base'][-1]=='transmission'
    assert t.groups['rim'][-2:]==('rim_local','side_response')
    assert 'transmission' not in v2_steps.FLAT['base']
    assert 'side_response' not in v2_steps.FLAT['rim']
    t.layers={}
    t.report=dict(transmission_checked=4,transmission_windows=3)
    def details(key):
        return steps.details(t,key)[-1]

    # Older reports only described the initial pass and accepted windows.
    assert details('transmission')==details('side_response')==steps.word('off')
    t.history.append('transmission')
    assert tr('已检查 {0} 条边',4) in details('transmission')
    assert tr('采纳 {0} 组透过率曲线',3) in details('transmission')

    initial=('curve','keep','keep','keep','masked','insufficient')
    final=('keep','local','peer','keep','masked','insufficient')
    def edges(modes):
        return [dict(index=i,mode=mode,confidence=.9-i*.1,pixels=int(mode in ('curve','local','peer')))
                for i,mode in enumerate(modes)]

    t.report.update(transmission_edges=edges(initial),transmission_checked=6,
                    transmission_pixels=1,transmission_sides=[0],
                    side_response_edges=edges(final),side_response_checked=5,
                    side_response_pixels=2,side_response_sides=[1,2])
    t.layers['transmission']=pixel_trace.Change(np.array([0]),np.array([4]),np.array([5]))
    first=details('transmission')
    assert details('side_response')==steps.word('off')
    t.history.extend(('rim_local','side_response'))
    t.layers['side_response']=pixel_trace.Change(np.array([1,2]),np.array([4,4]),np.array([3,5]))
    second=details('side_response')
    assert first==details('transmission')
    summary='已检查 {0}/{1} 条边 · 改动 {2} 条 · 保持 {3} 条'
    assert tr(summary,6,6,1,5) in first and tr(summary,5,6,2,4) in second
    assert tr('提亮 {0} px · 压暗 {1} px',1,0) in first
    assert tr('提亮 {0} px · 压暗 {1} px',1,1) in second
    for modes,stats in ((initial,first),(final,second)):
        assert tr('以下为合成前统计') not in stats
        for i,mode in enumerate(modes):
            assert f"#{i+1} {tr(v2_steps.TRANSMISSION_MODES[mode])} {90-i*10}%" in stats

    # A fit can be measured but not written, even on a side that the
    # earlier curve inversion changed. Its confidence is independent.
    initial_edges=t.report['transmission_edges']
    for i,kind in enumerate(('dark','normal','ring','unknown')):
        initial_edges[i]['fit']=dict(kind=kind,width=1.25,extra=.0675,confidence=.76,
                                     sigma=.54,offset=-.08,shared=i==0,pixels=0)
    fitted=details('transmission')
    assert fitted.startswith(first+'\n') and details('side_response')==second
    lines=fitted[len(first)+1:].splitlines()
    assert len(lines)==6 and tr('无拟合记录') in lines[4]
    assert tr('参考同框其他边') in lines[0] and tr('仅本边') in lines[1]
    for i,line in enumerate(lines[:4]):
        kind=tr(v2_steps.FIT_KINDS[initial_edges[i]['fit']['kind']])
        assert line.startswith(f"#{i+1} "+tr('拟合 {0} · 可信度 {1}',kind,'76%'))
        assert tr('拟合未写入') in line
        assert tr('宽 {0} px · 不透明度 {1} 个百分点','1.25','+6.75') in line
        assert tr('模糊 σ {0} px · 偏移 {1} px','0.54','-0.08') in line
    initial_edges[0]['fit'].update(pixels=1,offset=.09)
    updated=details('transmission')
    assert tr('拟合写入 {0} px','1') in updated and '+0.09' in updated
    for edge in initial_edges:
        edge.pop('fit',None)

    del t.layers['side_response']
    assert tr('以下为合成前统计') in details('side_response')
    assert first==details('transmission')
    for i in range(6,30):
        t.report['side_response_edges'].append(dict(index=i,mode='keep',confidence=0.,pixels=0))
    assert '#30 ' in details('side_response')


if __name__=='__main__':
    for language in ('zh','en','ja'):
        with patch.object(ui_locale,'LANG',language):
            check()
    print('Separate initial and final side decisions in all three languages OK')
