"""整本与每框的底图选择独立于批次保存的修复流程版本。"""
from ui_locale import tr
from dataclasses import replace

# 批次记录的是实际像素算法，应用版本由 app_info 维护。
CURRENT_FLOW = 'eromangadecensor-v3.1'
PREVIOUS_FLOWS = ('eromangadecensor-v3.0', 'eromangadecensor-v2.0','v1.7','v1.8','v1.13','v1.14','v1.15','v1.16','v1.17','v1.18','v1.19','v1.20','v1.21','v1.22','v1.23','v1.24','v1.25','v1.26','v1.0.1-preview','v1.0.2-preview','v1.0.3-preview','v1.0.4-preview','v1.0.5-preview','v1.0.6-preview','v1.0.7-preview','v1.0.8-preview','v1.0.9-preview','v1.0.10-preview','v1.0.11-preview','v1.0.12-preview','v1.0.13-preview','v1.0.14-preview','v1.0.15-preview','v1.0.16-preview','v1.0.17-preview','v1.0.18-preview','v1.0.19-preview','v1.0.20-preview','v1.0.21-preview','v1.0.22-preview','v1.0.23-preview','v1.0.24-preview','v1.0.25-preview','v1.0.26-preview','v1.0.27-preview','v1.0.28-preview','v1.0.29-preview','v1.0.30-preview','v1.0.31-preview','v1.0.32-preview','v1.0.33-preview','v1.0.34-preview','v1.0.35-preview','v1.0.36-preview','v1.0.37-preview','eromangadecensor-v1.0','eromangadecensor-v1.1-preview2','eromangadecensor-v1.1-preview3','eromangadecensor-v1.1-preview4','eromangadecensor-v1.1-preview5','eromangadecensor-v1.1-preview6','eromangadecensor-v1.1','eromangadecensor-v1.2-preview','eromangadecensor-v1.2-preview2','eromangadecensor-v1.2-preview3')


def check_flow(value):
    """保留旧选框和参数。v1.8 的实验性后处理已移除。"""
    if value not in (CURRENT_FLOW, *PREVIOUS_FLOWS):
        raise ValueError(tr('无法识别批次的修复流程。'))
    return CURRENT_FLOW


DEFAULT='flat'
V23='adaptive22'
V24='adaptive24'
PREVIOUS='adaptive25'
V26='adaptive26'
V11='adaptive_phase'
V12='adaptive_continuous'
V13='adaptive_lite'
V14='adaptive_white'
V15='adaptive_rim'
V16='adaptive_phase_rim'
GRID='adaptive_paper'
LITE=(V13,V14,V15,V16,GRID)
CONTINUOUS=(V12,*LITE)
PHASES=(V11,*CONTINUOUS)
INVERSE=(V26,*PHASES)
TONE=(PREVIOUS,*INVERSE)
LOCAL=(V24,*TONE)
CHOICES={DEFAULT:tr('平涂'), GRID:tr('网点')}
# 旧键只供历史批次续跑、对照和读入旧标注。新记录使用独立的键，以免重新解释旧数据。
OPTIONS={**CHOICES,V23:tr('2.3 网点'),V24:tr('2.4 网点'),PREVIOUS:tr('2.5 网点'),V26:tr('v1.0 网点'),V11:tr('v1.1 网点'),V12:tr('v1.2 网点'),V13:tr('v1.3 网点'),V14:tr('v1.4 网点'),V15:tr('v1.5 网点'),V16:tr('v1.6 网点'),'screen':tr('5.5 网点'),'auto':tr('旧自动判断'),'adaptive':tr('2.1 网点'),'smart':tr('网点优选')}
BALANCED=('smart',V23,*LOCAL)

def check(mode):
    if not isinstance(mode,str) or mode not in OPTIONS:
        raise ValueError(tr('恢复方式无效，可选 ')+'、'.join(CHOICES.values())+'。')
    return mode

def current(mode):
    """用于新建和导入，不更改已开始的旧批次。"""
    return DEFAULT if check(mode)==DEFAULT else GRID

def promote(r):
    choice=r.surface_override
    if choice is None or choice in CHOICES:return r
    return replace(r,surface_override=current(choice))

def promote_page(items,held):
    return tuple(map(promote,items)),tuple((promote(r),why) for r,why in held)

def promote_document(doc):
    """仅转换新批次的输入快照，不修改原标注及其校验摘要。"""
    def convert(item):
        mode=item.get('surface_override')
        return item if mode is None else dict(item,surface_override=current(mode))
    result=dict(doc)
    if 'surface' in doc:result['surface']=current(doc['surface'])
    for key in ('detections','withheld'):
        if key in doc:result[key]=[convert(item) for item in doc[key]]
    return result

def requested(r,default):
    value=getattr(r,'surface_override',None)
    return check(default if value is None else value)

def measure(data,mode,detect,sides=None,diagnostics=None,*,weak=None,proposals=None):
    if mode=='flat':return 0,False,None
    if mode=='adaptive' or mode in BALANCED:
        import numpy as np
        from adaptive_screen import detect as detect_grid
        options = {} if proposals is None else {'proposals':proposals}
        grid=detect_grid(data,None if sides is None else np.minimum.reduce(sides),weak=weak,**options)
        if mode in BALANCED and grid is not None:
            if diagnostics is not None:
                diagnostics['period_detected_px']=round(float(grid.period),5)
            if mode=='smart':
                from screen_balance import compatible
                step=detect(data)
                if compatible(grid,step):
                    return step,False,None
        return (float(grid.period),False,grid) if grid else (0,True,None)
    step=detect(data)
    if mode=='screen' and not step:return 4,True,None
    return step,False,None

def period(data,mode,detect):
    return measure(data,mode,detect)[:2]
