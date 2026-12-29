"""网点初始反算。由实测过渡修正透过率，保留原始采样和几何写回范围。"""
import numpy as np
from engine55 import unit
from phase_rim import _model


def _evidence(x,y,t,d,obs,trans,alpha,grid,*,fitted=True):
    """用两侧网格评估窄带暗差，拒绝缺乏波峰超限证据的边。"""
    outer=(d< -1.8)
    inner=(d>2.65)
    core=(d>=0.)&(d<2.)
    if min(inner.sum(),outer.sum(),core.sum())<34:
        return
    v=np.minimum(255.,obs/trans)
    flank=.5*(v[outer].mean()+v[inner].mean())
    gap=flank-v[core].mean()
    if gap<5. or flank<107. or abs(v[outer].mean()-v[inner].mean())>45.:
        return
    # 内部波峰明显越过纸白时，常规柔边假设可能低估内侧的衰减。
    # 只在两边都能观察到高对比网纹时测量。平坦区域和普通阴影不参与。
    high=obs[inner]/(1.-alpha)
    if min(v[inner].std(),v[outer].std())<33. or np.mean(high>266.)<.032:
        return
    # 波峰集中在单一亮度时，网纹本身的对比变化也会造成均值偏差。
    # 检查接近纸白的样本是否确有一段连续的超限分布。
    highlights=high[high>250.]
    if len(highlights)<8 or np.std(highlights)<14.5:
        return
    # 内侧本身更暗的原画不能作为连续暗带校正。要求内侧也出现亮度回升。
    if v[inner].mean()-v[core].mean()<max(3.,.36*gap):
        return
    fit=_model(x,y,t,d,v,grid)
    if fit is None:
        return
    pred,err,noise,coef=fit
    amplitude=np.linalg.norm(coef[3:7])*.707
    if amplitude<18. or abs(coef[2])>25. or noise>78.:
        return
    # 参照误差也受纸白截断与墨线影响。用相同截断范围扣除两侧的偏差。
    cutoff=np.clip(.8*amplitude+1.25*noise,46.,99.)
    err=np.clip(err,-cutoff,cutoff)
    err-=.5*(err[outer].mean()+err[inner].mean())
    # 跨边界的原生台阶通常没有紧邻边缘的反向起伏。
    fringe=(d>=-1.7)&(d<-.38)
    middle=(d>=-.15)&(d<1.48)
    if fringe.sum()<12 or middle.sum()<16:
        return
    if np.median(err[fringe])>-1.5 or np.median(err[middle])<4.:
        return
    if coef[2]<-9.:
        return
    # 周期模型足够精确时，再核对明暗两种相位。透过率损失使亮相位
    # 衰减得更多，等量平移或暗相位更深通常是原画阴影或对比度变化。
    if noise<.24*amplitude:
        # 没有独立的亚像素边位拟合时，半像素位移也可能令中位数越过阈值。
        # 外侧应出现与内侧暗化相称的反向起伏，排除单侧阴影和贴边墨线。
        if not fitted and np.mean(err[fringe])>-max(1.5,.12*np.median(err[middle])):
            return
        level=pred-coef[0]
        bright=level>10.
        dark=level< -10.
        ref=outer|inner
        if min((bright&middle).sum(),(dark&middle).sum(),(ref&bright).sum(),(ref&dark).sum())<7:
            return
        br=err[middle&bright].mean()-err[ref&bright].mean()
        dk=err[middle&dark].mean()-err[ref&dark].mean()
        if br<max(9.,dk+3.) or np.median(err[fringe])-np.median(err[outer])>-1.5:
            return
    return v,err,outer|inner,gap,coef[0]


def _profile(x,y,t,d,obs,trans,alpha,grid,*,fitted=True):
    """固定两侧网纹参照，分组拟合不对称的附加吸收并交叉核对。"""
    evidence=_evidence(x,y,t,d,obs,trans,alpha,grid,fitted=fitted)
    if evidence is None:
        return
    v,err,ref,gap,tone=evidence
    clear=unit((v-25.)/43.)
    bias=(err[ref]@clear[ref])/max(1.,clear[ref].sum())
    near=(d>=-.42)&(d<2.22)
    z=d[near]
    clean=clear[near]
    e=err[near]
    residual=(e-bias)*clean
    band=(z>=0.)&(z<2.)
    signal=residual[band].sum()/max(1.,clean[band].sum())
    if min(signal,e[band].mean())<4.:
        return
    # 用不同的网点周期组分别估算剖面。相邻采样层共享权重，但不要求左右对称。
    fold=(np.floor((t[near]-t.min())/grid.period).astype(int)%2)==0
    nodes=np.array([-.22,.28,.78,1.28,1.78,2.15])
    w=np.maximum(0.,1.-abs(nodes[:,None]-z)/.75)
    def curve(use):
        wt=w*use
        n=wt@clean
        values=wt@residual/np.maximum(1.,n)
        return values*unit(n/6.)
    a,b=curve(fold),curve(~fold)
    strength=min(gap,signal)
    bound=min(52.,2.7*strength)
    # 用另一组数据检查拟合出的曲线能否消除暗差。只有单个位置偏暗时退回原值。
    limit=1.
    for other,hold in ((a,~fold),(b,fold)):
        if (other[1:5]>2.).sum()<2:
            return
        check=hold&band
        if clean[check].sum()<11:
            return
        depth=np.interp(z[check],nodes,other.clip(0.,bound))
        old=residual[check].sum()
        amount=depth@clean[check]
        if min(old,amount)<2.1*clean[check].sum():
            return
        limit=min(limit,1.75*old/amount)
    if limit<.42:
        return
    target=np.clip(.5*(a+b)-.08*abs(a-b),0.,bound)
    level=np.interp(z,nodes,target)*unit((z+.42)/.39)*unit((2.22-z)/.70)
    # 按亮度偏差反求局部透过率，在观测域做一次除法。笔画、角点和白色峰值受保护。
    prev=trans[near]
    px=v[near]
    scale=np.clip(tone,120.,235.)
    guard=clean*unit((255.-px)/28.)
    def invert(ratio):
        level_at=level*ratio
        loss=np.minimum(alpha*.28,prev*level_at/(scale+level_at))*guard
        value=obs[near]/np.maximum(.075,prev-loss)
        return np.clip(value-px,0.,np.minimum(255.-px,55.))
    # 饱和白点和墨线的可用增量较小。把实际反算后的带内亮度作为约束，
    # 用有界搜索求得所需的透过率调整，不把未能分配的亮度强加给其他像素。
    room=min(gap-1.5,signal)*limit
    low,high=0.,2.2
    for _ in range(6):
        mid=.5*(low+high)
        if invert(mid)[band].mean()<=room:
            low=mid
        else:
            high=mid
    correction=np.zeros_like(d)
    correction[near]=invert(low)
    return correction


def calibrate(raw,mask,inv,bands,alpha,grid,report):
    """按真实边段拟合。求解器只使用沿边和法向坐标，不假设边数或对边。"""
    if not .12<alpha<.86:
        return inv
    result=inv
    changed=0
    hits=0
    for band in bands:
        x,y,t,d,length=band.x,band.y,band.t,band.d,band.length
        if len(x)<160:
            continue
        obs=raw[band.pos]
        coverage=mask[band.pos]
        span=np.ptp(t)
        window=float(np.clip(21.*grid.period,56.,108.))
        radius=.5*min(span,window)
        if radius<10.:
            continue
        count=1+int(np.ceil(3.*max(0.,span-window)/window))
        num=np.zeros_like(t)
        den=np.zeros_like(t)
        side_hits=0
        for mid in np.linspace(t[0]+radius,t[-1]-radius,count):
            lo,hi=np.searchsorted(t,mid-radius),np.searchsorted(t,mid+radius,side='right')
            loc=slice(lo,hi)
            taper=unit(1.-abs(t[loc]-mid)/radius)
            den[loc]+=taper
            change=_profile(x[loc],y[loc],t[loc],d[loc],obs[loc],1.-alpha*coverage[loc],alpha,grid,fitted=band.fitted)
            if change is None:
                continue
            num[loc]+=taper*change
            side_hits+=1
        lift=band.taper*num/np.maximum(.24,den)
        select=(lift>.1)&(coverage>0.)
        if not select.any():
            continue
        # 用原始两侧的亮度做最后一次整边检查，防止局部重叠窗口过补。
        good=(t>=5.)&(t<length-5.)
        core=good&(d>=0.)&(d<2.)
        outer=good&(d>=-5.9)&(d< -1.7)
        inner=good&(d>=2.55)&(d<5.9)
        if min(core.sum(),outer.sum(),inner.sum())<12:
            continue
        base=inv[band.pos]
        budget=.5*(base[outer].mean()+base[inner].mean())-base[core].mean()
        lift*=unit((budget-1.5)/max(1.,lift[core].mean()))
        select &= lift>.1
        if not select.any():
            continue
        if result is inv:
            result=inv.copy()
        result[tuple(k[select] for k in band.pos)]+=lift[select]
        hits+=side_hits
        changed+=int(select.sum())
    if changed:
        report.update(initial_edge_pixels=changed,initial_edge_windows=hits)
    return result


def select(bands,edge_prior,corrected,reference,baseline,report):
    """根据原有三项修正之后的剩余暗差限幅，避免用候选反算结果为自身测光。"""
    pos,prior=edge_prior
    texture=reference[pos]-prior
    candidate=corrected[pos]+np.minimum(texture,0.)
    lift=np.zeros_like(baseline,dtype=float)
    lift[pos]=np.maximum(0.,candidate-baseline[pos])*unit((reference[pos]-24.)/22.)
    for side in bands:
        values=lift[side.pos]
        if not np.any(values>.0):
            continue
        d,t=side.d,side.t
        area=(t>=5.)&(t<side.length-5.)&(abs(d)<6.)
        outside=area&(d>=-5.9)&(d< -1.7)
        inside=area&(d>=2.55)&(d<5.9)
        mid=area&(d>=0.)&(d<2.)
        if min(outside.sum(),inside.sum(),mid.sum())<12:
            scale=0.
        else:
            v=baseline[side.pos]
            available=.5*(v[outside].mean()+v[inside].mean())-v[mid].mean()
            increase=values[mid].mean()
            scale=unit((available-2.45)/max(2.,increase))
        # 在矩形拐角处，相邻边可以共享参照，不能共享待写入像素。
        part=abs(d)<2.5
        lift[tuple(k[part] for k in side.pos)]*=scale
    increase=lift[pos]
    if not np.any(increase>.1):
        return baseline
    result=baseline.copy()
    result[pos]+=increase
    report['initial_edge_selected']=int(np.sum(np.rint(result[pos])!=np.rint(baseline[pos])))
    return result
