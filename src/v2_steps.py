"""Inspector layouts use the solver's decisions, including rejected samples."""
from halftone_pipeline import GROUPS, PHASE_WRITES
from ui_locale import tr

GRID = dict(GROUPS, rim=('border',*GROUPS['rim']))
FLAT = dict(metering=GROUPS['metering'],base=('inverse','polygon'),
            rim=('border',),paper=('flat_smooth','flat_paper'),finish=('chroma',))


def layout(flat):
    groups=FLAT if flat else GRID
    owner={key:group for group,keys in groups.items() for key in keys}
    return groups,owner,groups if flat else dict(groups,adaptive=PHASE_WRITES)


LABELS={
    'border':'自适应深边反算',
    'flat_smooth':'平涂降噪与渐变保护',
    'flat_paper':'连通白底校准',
    'flat_stages':'平涂模块',
}


def describe(t,name,state,word):
    r=t.report
    stats=word('applied',f'{t.count(name):,}') if state=='changed' else word(state)
    if name=='border' or (t.flat and name=='rim'):
        if r.get('border_sides'):
            why=tr('修正边序号 {0}',', '.join(str(i+1) for i in r['border_sides']))
        elif r.get('border_checked'):
            why=tr('没有可靠的边缘加深证据。')
        else:
            why=tr('没有足够的跨边样本，沿用基础反算。')
        return (tr('沿真实轮廓分段检查边缘透过率。'),
                tr('仅补偿证据充分的局部加深，保留笔画和正常柔边。'),
                ' · '.join((stats,tr('采用 {0}/{1} 段',r.get('border_windows',0),r.get('border_checked',0)),why)))
    if name=='flat_smooth' or (t.flat and name=='paper'):
        return (tr('检查平滑区域的噪声和明暗梯度。'),
                tr('在两个尺度上核对局部趋势，保护线条和明暗分界。'),
                stats+' · '+tr('噪声估计 {0}',r.get('flat_noise','–')))
    if name=='flat_paper':
        return (tr('框外有可靠白底，且与当前区域相连。'),
                tr('用框外纸白校准相连的亮区，保留独立的浅灰色块。'),
                stats+' · '+tr('白底参考 {0}',r.get('flat_white') or '–'))
    return None
