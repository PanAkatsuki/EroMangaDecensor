"""在同相位处理结束后，沿均匀色块的实际轮廓分段标定剩余的透过率误差。"""
import cv2
import numpy as np
from local_screen import unit
from screen_tone import _profile

# 负数在框外。各距离带用相交的三角窗统计，输出只写入原有柔边及其内侧。
_NODES = np.arange(-1.,3.01,.5)


def _estimate(d,along,ref,base,raw,w,alpha,adaptive=False,plain=False):
    """估算同一边段内不同法向位置的有效覆盖率差，两组交错样本需独立支持。"""
    # 每组需要跨多个网点。亮度差用局部参考归一化，减小网点起伏的影响。
    span = np.ptp(along) if adaptive else 60.
    support = np.clip(span/42.,.25,1.)
    if np.count_nonzero(w>.45)<68*support:
        return
    step = np.clip(span/5.,2.,6.)
    fold = (np.floor(along/step).astype(int)%2)==0
    win = np.maximum(0.,1.-abs(_NODES[:,None]-d)/.74)*w
    if plain:
        # 无网格时缺少亮暗相位的独立证据，要求向内的落差明显超过两侧。
        def gap(low,high):
            mask = w*((d>=low)&(d<high))
            return mask@np.clip(ref-base,-35.,35.)/max(1.,mask.sum())
        shoulder = gap(.75,1.75)
        if shoulder<14. or shoulder-gap(-.85,.22)<7.:
            return
    profiles = []
    for group in (fold,~fold):
        weights = win*group
        n = weights.sum(axis=1)
        if np.min(n[2:7])<5.*support:
            return
        weights /= np.maximum(n[:,None],1.e-5)
        target = weights@ref
        prev = weights@base
        observed = weights@raw
        # 原图观测值分别除以已有结果和参考亮度，得到旧、新透过率。
        old = observed/np.maximum(prev,1.)
        new = observed/np.maximum(target,1.)
        # 相邻层之间只容许小幅剩余误差。测得的过渡宽度、覆盖增量由各带独立决定。
        measured = (1.-new)/alpha
        baseline = (1.-old)/alpha
        valid = (n>=4.*support) & (measured>-.08) & (measured<1.13)
        if np.count_nonzero(valid[4:7])<2:
            return
        delta = np.clip(measured-baseline,-.085,.085)
        gain = alpha*delta/np.maximum(old-alpha*delta,.12)
        profiles.append(np.where(valid,gain*prev,0.))
    a,b = profiles
    mean = (a+b)*.5
    # 连续的偏暗必须延伸至边界内侧。居中的孤立窄谷更像人工描线。
    shoulder = slice(4,7)
    if min(a[shoulder].mean(),b[shoulder].mean())<1.2 or mean[shoulder].mean()<2.4:
        return
    if mean[2:4].mean()<-.4 or mean[2:4].max()>mean[shoulder].mean()+5.:
        return
    if np.mean(abs(a[2:7]-b[2:7]))>7. or mean.max()>20.:
        return
    reliable = unit((mean[shoulder].mean()-1.7)/1.9)
    # 抑制偏差较大的频带，保留原有网纹的明暗比例。
    correction = np.clip(mean-.07*abs(a-b),0.,13.)*reliable
    return correction*unit((span-5.)/12.)


def _reference(side,src,centers,inner,near=False):
    """沿真实线段取多种法向距离。用局部中位数找连续底色，孤立墨线不拉低均值。"""
    z=side.d if inner else -side.d
    sel=z>=(2.65 if inner else 1.65)
    if near:
        sel &= z<(4.35 if inner else 3.65)
    t=side.t[sel]
    if len(t)<4:
        return
    z=z[sel]
    v=src[side.y[sel],side.x[sel]]
    lo,hi=np.searchsorted(t,[centers-2.35,centers+2.35])
    n=hi-lo
    if n.max()<4:
        return
    col=np.arange(n.max())
    i=np.minimum(lo[:,None]+col,len(t)-1)
    valid=col<n[:,None]
    values=v[i]
    median=np.sort(np.where(valid,values,256.),axis=1)[np.arange(len(n)),n//2]
    # 先按一致性选择样本，再偏向距离较近、在同一法线上的位置。
    agreement=unit((18.-abs(values-median[:,None]))/11.)*valid
    confidence=unit((agreement.sum(axis=1)/np.maximum(n,1)-.48)/.34)
    confidence*=unit((agreement.sum(axis=1)-2.)/4.)
    w=agreement/(1.+.19*(t[i]-centers[:,None])**2+.14*(z[i]-3.)**2)
    total=np.maximum(.001,w.sum(axis=1))
    value=(w*values).sum(axis=1)/total
    spread=np.sqrt((w*(values-value[:,None])**2).sum(axis=1)/total)
    distance=(w*z[i]).sum(axis=1)/total
    return value,distance,confidence*unit((8.-spread)/4.)


def _local_estimate(side,src,pos,t,px,observed,alpha,period,interference):
    """分段估计中的局部截面。仅在内外稳定、暗带连续且有多个法向层支持时使用。"""
    if len(t)<12 or np.ptp(t)<5. or alpha<.08 or not np.any(interference):
        return
    bins,index=np.unique(np.floor(t).astype(int),return_inverse=True)
    centers=bins+.5
    outer=_reference(side,src,centers,False)
    inner=_reference(side,src,centers,True)
    if outer is None or inner is None:
        return
    def choose(broad,is_inner):
        narrow=_reference(side,src,centers,is_inner,near=True)
        if narrow is None:
            return broad
        # 只有较远的样本受到污染时才缩短距离。
        use=narrow[2]>broad[2]+.08
        return tuple(np.where(use,x,y) for x,y in zip(narrow,broad))
    left,lo,a=choose(outer,False)
    right,hi,b=choose(inner,True)
    agree=a*b*unit((16.-abs(left-right))/9.)*unit((np.minimum(left,right)-110.)/58.)
    if np.sum(agree)<3.:
        return
    slope=(right-left)/np.maximum(.5,hi+lo)
    ref=left[index]+slope[index]*(pos+lo[index])
    # 暗带与原生线条相交时，深色像素不参与测量，也不接受补偿。
    gap=ref-px
    scale=np.maximum(ref,1.)
    support=agree[index]*unit((.34-abs(gap)/scale)/.09)*unit((px-76.)/45.)
    if support.sum()<7.:
        return
    # 每个局部窗口独立核对交错的两组观测，保留端部有墨线的短段。
    radius=float(np.clip(1.65*period,5.,8.))
    start,stop=np.searchsorted(t,[centers-radius,centers+radius])
    j=np.arange((stop-start).max())
    idx=np.minimum(start[:,None]+j,len(t)-1)
    z=pos[idx]
    wt=support[idx]*(j<(stop-start)[:,None])*unit(1.-.65*abs(t[idx]-centers[:,None])/radius)
    # 原采样位置大多稳定的区间保留原有分段或同相位估计。
    blocked=(wt*interference[idx]).sum(axis=1)/np.maximum(1.,wt.sum(axis=1))
    relative=np.clip(gap/scale,-.16,.25)[idx]
    def measure(use):
        weight=wt*use
        mass=weight.sum(axis=1)
        return (weight*relative).sum(axis=1)/np.maximum(1.,mass),mass
    core=(z>=.3)&(z<1.65)
    fold=(index[idx]%2)==0
    first,n1=measure(core&fold)
    second,n2=measure(core&~fold)
    # 边界内层和近外层应同时有衰减，单根窄线或长期色阶差不满足这一条件。
    center,_=measure((z>=-.35)&(z<.68))
    shoulder,_=measure((z>=1.25)&(z<2.35))
    peak=.5*(first+second)
    trust=unit((np.minimum(n1,n2)-.8)/1.75)*unit((np.minimum(first,second)-.044)/.036)
    trust*=unit((peak-.068)/.035)*unit((.12-abs(first-second))/.065)
    trust*=unit((center-.015)/.03)*unit((shoulder-.011)/.027)
    trust*=unit((blocked-.42)/.34)
    trust*=unit((trust-.10)/.22)
    # 仅一个交叉点的局部落差不能代替一段边。按网点周期累计连续的可靠长度。
    lo,hi=np.searchsorted(centers,[centers-radius,centers+radius])
    total=np.r_[0.,np.cumsum(agree*trust)]
    trust*=unit(((total[hi]-total[lo])/period-.85)/.7)
    if not np.any(trust):
        return
    # 用局部亮度目标反推残余透过率。只能消除当前像素与参照之间的暗差。
    nearby=wt*unit(1.-abs(z-1.)/1.25)
    norm=np.maximum(nearby.sum(axis=1),1.)
    local=(nearby*relative).sum(axis=1)/norm
    old=observed/np.maximum(px,1.)
    wanted=observed/scale
    budget=np.minimum(.27*alpha,.9*old*local[index]+.045)
    loss=np.clip(old-wanted,0.,np.maximum(0.,budget))
    gain=loss/np.maximum(old-loss,.08)
    shape=unit((pos+1.1)/.82)*unit((2.95-pos)/.86)
    lift=np.minimum(px*gain,np.maximum(0.,gap)*.95)*shape*support*trust[index]
    return lift,int(np.count_nonzero(trust>.1))


def _mixed_profile(u,d,px,x,y,grid):
    """混合网纹中只估计衰减比例，保留原像素的亮暗排列。"""
    from phase_rim import _model
    outer,inner=d< -1.55,d>2.45
    ref=outer|inner
    center=(d>=-.35)&(d<1.86)
    peak=(d>=.16)&(d<1.12)
    if min(outer.sum(),inner.sum(),center.sum())<34 or peak.sum()<22:
        return
    if min(px[outer].std(),px[inner].std())<42.:
        return
    # 检查两侧的亮网点在边缘是否同时消失。仅有均值落差可能是阴影或墨线。
    if abs(px[outer].mean()-px[inner].mean())>34.:
        return
    bright=np.clip((px-221.)/20.,0.,1.)
    if min(bright[inner].mean(),bright[outer].mean())<.12:
        return
    if bright[peak].mean()>.24*bright[ref].mean():
        return
    # 两档高分位应一起衰减，排除只改变明暗占比、仍有正常高光的区域。
    high=np.percentile(px[ref],(91,97))
    drop=high-np.percentile(px[peak],(91,97))
    if drop[0]<24. or drop[1]<max(19.,.73*drop[0]) or drop[0]>90.:
        return
    model=_model(x,y,u,d,px,grid)
    if model is None:
        return
    pred,err,noise,coef=model
    amp=min(np.hypot(*coef[3:5]),np.hypot(*coef[5:7]))
    if amp<28. or coef[0]<110. or abs(coef[2])>28. or noise<18. or noise>80.:
        return
    def corr(m):
        a,b=px[m],pred[m]
        a,b=a-a.mean(),b-b.mean()
        return (a@b)/max(1.,np.sqrt((a@a)*(b@b)))
    if min(corr(outer),corr(inner))<.42 or corr(center)<.30:
        return
    # 用相位残差检查亮度谷。切除离群值，避免墨线或单侧阴影主导统计。
    delta=np.clip(err,-100.,100.)
    base=.5*(delta[outer].mean()+delta[inner].mean())
    def gap(m):
        return delta[m].mean()-base if m.sum()>=8 else 0.
    signal=gap(center)
    sigma=delta[center].std()/np.sqrt(center.sum())
    if signal<max(8.,1.70*sigma):
        return
    fold=np.floor((u-u[0])/grid.period).astype(int)%2==0
    a,b=gap(center&fold),gap(center&~fold)
    front=gap((d>=-.50)&(d<.91))
    back=gap((d>=.91)&(d<1.94))
    if min(a,b)<max(2.,.15*signal) or (min(front,back)<.12*signal and gap(peak)<1.28*signal):
        return
    left=gap((d>=-1.9)&(d<-.55))
    right=gap((d>=2.04)&(d<3.35))
    if signal-max(left,right)<max(4.,.33*signal):
        return
    clear=px>=30.
    if min((center&clear).sum(),(ref&clear).sum())<23:
        return
    clean=gap(center&clear)-gap(ref&clear)
    if clean<max(6.,.4*signal):
        return
    # 在邻近网点上核对暗差，局部已经够亮的区间不沿用整段的增益。
    lo,hi=np.searchsorted(u,[u-2.*grid.period,u+2.*grid.period])
    def sums(a):
        s=np.r_[0.,np.cumsum(a)]
        return s[hi]-s[lo]
    def nearby(m,prior):
        k=m&clear
        return (sums(k*delta)+prior*5.)/(sums(k)+5.)
    field=nearby(center,gap(center&clear)+base)-nearby(ref,gap(ref&clear)+base)
    trust=unit((signal-sigma)/5.)*unit((min(a,b)-1.)/5.)*unit((clean-4.)/7.)
    trust*=unit((field+10.)/18.)
    # 用实测亮端推算透过率。较暗的相位、连片深墨和边界之外逐渐衰减到零。
    ratio=np.mean(drop/(high-drop))
    gain=min(.36,ratio,3.1*clean/max(coef[0],1.))
    shape=unit((d+.54)/.75)*unit((1.91-d)/.87)
    protect=unit((px-25.)/50.)*unit((185.-abs(err-base))/62.)
    return trust*shape*protect*np.minimum(255.-px,gain*px)


def _mixed_estimate(strip,z,data,grid):
    """从两侧的可用样本独立估计每段。失败窗口仍参与渐隐，避免形成新接缝。"""
    t=strip.t
    span=np.ptp(t)
    width=float(np.clip(11.6*grid.period,32.,56.))
    if span<width+grid.period or np.std(data)<46.:
        return
    radius=width*.5
    count=1+int(np.ceil(4*max(0.,span-width)/width))
    den,num=np.zeros_like(t),np.zeros_like(t)
    accepted=[]
    count=min(count,1+int(np.floor((span-width)/grid.period)))
    for mid in np.linspace(t[0]+radius,t[-1]-radius,count):
        loc=slice(*np.searchsorted(t,(mid-radius,mid+radius)))
        u=t[loc]
        blend=unit(1.-abs(u-mid)/radius)
        lift=_mixed_profile(u,z[loc],data[loc],strip.x[loc],strip.y[loc],grid)
        accepted.append((mid,loc,blend,lift))
    # 独立的细线、阴影偶尔也能在一个截面产生同样的亮端缺失。
    # 至少两个位置不同的相邻窗口确认，才沿该段应用增益。
    hits=0
    for i,(mid,loc,blend,lift) in enumerate(accepted):
        supported=any(other is not None and abs(mid-center)>=.99*grid.period
                      for center,_,_,other in accepted[max(0,i-1):i+2])
        if lift is None or not supported:
            den[loc]+=.35*blend
            continue
        den[loc]+=blend
        num[loc]+=blend*lift
        hits+=1
    if hits:
        return num/np.maximum(.26,den)*unit((strip.end-2.)/3.),hits


def _screen_estimate(strip,src,y,x,grid,shift):
    """分段参考中有强网纹时，把实测网格从稳定性统计中扣除。"""
    # 复用现有的网格拟合，不调用同相位修正，也不把拟合结果直接写回。
    from phase_rim import _model
    if len(y)<24:
        return
    period=float(grid.period)
    t=strip.t
    z=strip.d-shift
    if len(t)<24 or np.ptp(t)<max(12.,4.*period) or z.max()<3.6:
        return
    sy,sx=strip.y,strip.x
    data=src[sy,sx]
    # 只用两侧的正常样本估计底色和二维网点。中间的待测带不参与拟合。
    width=float(np.clip(8.5*period,23.,45.))
    span=np.ptp(t)
    radius=min(span,width)*.5
    count=1+int(np.ceil(3*max(0.,span-width)/width))
    den=np.zeros_like(t)
    num=np.zeros_like(t)
    original=np.zeros_like(t)
    hits=0
    for mid in np.linspace(t[0]+radius,t[-1]-radius,count):
        start,end=np.searchsorted(t,(mid-radius,mid+radius))
        loc=slice(start,end)
        u,d,px=t[loc],z[loc],data[loc]
        blend=unit(1.-abs(u-mid)/radius)
        den[loc]+=blend
        outer,inner=d< -1.55,d>2.45
        if min(outer.sum(),inner.sum())<22:
            continue
        # 浅网点仍由原有的分段测量负责。
        if min(px[outer].std(),px[inner].std())<35.:
            continue
        model=_model(sx[loc],sy[loc],u,d,px,grid)
        if model is None:
            continue
        pred,err,noise,coef=model
        amp=min(np.hypot(*coef[3:5]),np.hypot(*coef[5:7]))
        if amp<26. or coef[0]<97. or abs(coef[2])>21.:
            continue
        # 原始网点的明暗起伏不计入散差。仍须由两侧样本分别支持本段网格。
        scatter=max(1.48*np.median(abs(err[m])) for m in (outer,inner))
        if scatter>min(27.,.43*amp) or noise>23.:
            continue
        center=(d>=-.18)&(d<1.7)
        if center.sum()<16:
            continue
        # 限制异常点对亮度差的贡献。
        cap=min(78.,38.+2.2*noise)
        residual=np.clip(err,-cap,cap)
        # 浓网点的暗部和高光常带有谐波或截断。按相位亮度扣掉两侧已有的偏差。
        level=pred-coef[0]
        scale=max(25.,amp*.6)
        row=np.clip(level/scale,-1.,1.)
        def offset(mask):
            dark=mask&(row<-.35)
            light=mask&(row>.35)
            if min(dark.sum(),light.sum())<5:
                return
            return np.median(residual[dark]),np.median(residual[light])
        left,right=offset(outer),offset(inner)
        if left is None or right is None:
            continue
        lo,hi=.5*(np.array(left)+right)
        bias=.5*(lo+hi)+.5*(hi-lo)*row
        gap=residual-bias
        weight=unit((cap*2.2-abs(err))/(cap*.9))
        wt=weight*center
        if wt.sum()<15:
            continue
        def avg(mask):
            w=weight*mask
            return w@gap/max(w.sum(),1.)
        # 交错边段和两个距离带均需支持同向暗差。
        fold=np.floor((u-u[0])/period).astype(int)%2==0
        groups=(center&fold,center&~fold,center&(d<.72),center&(d>=.72))
        if any(weight[m].sum()<4. for m in groups):
            continue
        values=np.array([avg(m) for m in groups])
        signal=avg(center)
        if min(values)<max(3.,.25*signal) or signal<max(6.,.52*noise):
            continue
        # 整条边的自然阴影常表现为整体平移，透过率或对比度误差会随网点相位改变。
        low=center&(pred<coef[0]-13.)
        high=center&(pred>coef[0]+13.)
        if min(weight[low].sum(),weight[high].sum())<5.:
            continue
        contrast=avg(low)-avg(high)
        threshold=max(.24*amp,noise,.90*signal)
        trust=unit((abs(contrast)-threshold)/max(4.,.09*amp))
        trust*=unit((signal-max(.12*amp,.40*noise))/5.)*unit((amp-24.)/16.)
        if trust<.12:
            continue
        # 仅补偿低于参考的亮度，限制深墨、角点和距离边缘较远处的改动。
        shape=unit((d+.56)/.55)*unit((2.15-d)/.78)
        border=weight*unit((strip.end[loc]-2.)/3.)
        prior=np.minimum(np.maximum(0.,err-bias-1.5)*.74,min(38.,1.9*signal))
        original[loc]+=blend*trust*shape*border*unit((px-22.)/28.)*prior
        gate=shape*unit((px-22.)/12.)
        # 单个很深的网点也会触底。只有两侧网格都足够清晰、周围没有相连深墨，
        # 且当前落在预期的暗相位时，才允许对这种孤立暗点作有限补偿。
        dark=(px<34.)&(pred<coef[0]-.65*amp)&(pred>px+4.)
        if dark.any() and scatter<.39*amp and contrast>threshold:
            iy,ix=sy[loc][dark],sx[loc][dark]
            count=np.zeros(len(iy),int)
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(1,-1),(-1,1)):
                count+=src[(iy+dy).clip(0,src.shape[0]-1),(ix+dx).clip(0,src.shape[1]-1)]<45.
            gate[dark]=np.maximum(gate[dark],shape[dark]*(count==0)*.78)
        gate*=border
        # 清晰网格中误差随相位变化时，按本段实际残差补偿。
        delta=np.minimum(np.maximum(0.,err-bias-.75)*.96,min(57.,3.15*signal))
        num[loc]+=blend*min(1.,1.75*trust)*gate*delta
        hits+=1
    # 相位拟合清楚的长边可能已经被原估计充分补偿。用边缘实测均值限制
    # 额外增量，衰减只作用于本次新增的部分，保留旧候选供后续同相位比较。
    prior=original/np.maximum(.45,den)
    lift=np.maximum(prior,num/np.maximum(.23,den))
    if hits:
        ok=strip.end>=5.
        outside=ok&(z>=-5.9)&(z< -1.7)
        inside=ok&(z>=2.55)&(z<5.9)
        band=ok&(z>=0.)&(z<2.)
        if min(outside.sum(),inside.sum(),band.sum())>=14:
            ref=.5*(data[inside].mean()+data[outside].mean())
            room=ref-(data[band]+prior[band]).mean()
            extra=(lift[band]-prior[band]).mean()
            lift=prior+unit((room-1.)/max(extra,3.))*(lift-prior)
        else:
            lift=prior
    mixed=_mixed_estimate(strip,z,data,grid)
    if mixed is not None:
        lift=np.maximum(lift,mixed[0])
        hits+=mixed[1]
    if not hits:
        return
    # 轮廓样本和矩形采样的顺序可能不同。按真实像素位置映射，不跨越相邻边段。
    idx=sy*src.shape[1]+sx
    order=np.argsort(idx)
    target=y*src.shape[1]+x
    i=order[np.minimum(np.searchsorted(idx[order],target),len(idx)-1)]
    lift=np.where(idx[i]==target,lift[i],0.)
    if np.max(lift)>.1:
        return lift,hits


def _edge(raw,src,inside,valid,d,along,length,normal,alpha,span,smooth,spread,edge=None,plain=False,strip=None,period=3.,grid=None,shift=0.):
    if edge is None:
        y,x = np.nonzero(inside & (d> -1.45) & (d<3.) & (along>4.) & (along<length-4.))
        if len(y)<90:
            return
        order = np.argsort(along[y,x])
        y,x = y[order],x[order]
        pos,t = d[y,x],along[y,x]
    else:
        sel = edge.targets(inside)
        if not sel.any():
            return
        y,x,pos,t = edge.y[sel],edge.x[sel],edge.d[sel],edge.t[sel]
        # 以当前能看见的边段为准，超大多边形的分块不能沿整条边空转。
        start = max(0.,t.min()-1.25)
        length = min(length,t.max()+1.25)-start
        t = t-start
    # 同一截面上比较内外两侧，跳过图像截断、边线交叉及网纹剧变的位置。
    def sample(offset):
        xx = np.rint(x+normal[0]*(offset-pos)).astype(int).clip(0,d.shape[1]-1)
        yy = np.rint(y+normal[1]*(offset-pos)).astype(int).clip(0,d.shape[0]-1)
        return yy,xx
    reach = 4.8
    if edge is not None:
        reach = float(np.clip(edge.d.max()-.25,2.4,4.8))
    outer,inner = sample(-4.2),sample(reach)
    left,right = smooth[outer],smooth[inner]
    use = valid[outer] & valid[inner] & (d[outer]<-3.) & (d[inner]>min(3.5,reach-.85))
    ref = left+(right-left)*np.clip((pos+4.2)/(4.2+reach),0.,1.)
    px = src[y,x]
    support = unit((26.-abs(left-right))/13.)*unit((np.minimum(left,right)-115.)/60.)
    support *= unit((38.-np.maximum(spread[outer],spread[inner]))/16.)*use
    support *= unit((60.-abs(ref-px))/24.)
    signal = raw[y,x]
    local = None
    if strip is not None:
        along_t=t if edge is None else t+start
        interference=unit((np.maximum(spread[outer],spread[inner])-22.)/16.)
        local=_local_estimate(strip,src,pos,along_t,px,signal,alpha,period,interference)
        # 原始亮度波动过大时，再检查扣除规律网点后的参考。两个估计互为候选。
        if grid is not None and alpha>.08 and np.count_nonzero(interference>.6)>=20:
            screened=_screen_estimate(strip,src,y,x,grid,shift)
            if screened is not None:
                if local is None:
                    local=screened
                else:
                    local=np.maximum(local[0],screened[0]),local[1]+screened[1]
    correction = np.zeros_like(pos)
    norm = np.zeros_like(pos)
    passed = 0
    # 三分之一窗长步距。失败窗口同样计入分母，改动平滑衰减至零。
    length_used = min(length,span)
    count = 1+int(np.ceil(3*(length-length_used)/span))
    for mid in np.linspace(length_used*.5,length-length_used*.5,count):
        l,h = np.searchsorted(t,(mid-.5*span,mid+.5*span))
        if h-l<(16 if edge is not None else 80):
            continue
        s = slice(l,h)
        taper = unit(1.-2.*abs(t[s]-mid)/span)
        norm[s] += taper
        curve = _estimate(pos[s],t[s],ref[s],px[s],signal[s],support[s],alpha,adaptive=edge is not None,plain=plain)
        if curve is None:
            continue
        correction[s] += taper*np.interp(pos[s],_NODES,curve)
        passed += 1
    if not passed and local is None:
        return
    correction /= np.maximum(norm,1.)
    protect = unit((px-65.)/70.)*unit((3.-pos)/.9)*unit((pos+1.45)/.75)
    corner = 4. if edge is None else min(4.,.085*length)
    protect *= unit((np.minimum(t,length-t)-corner)/max(2.,1.25*corner))*support
    gain = correction/np.maximum(ref,1.)
    lift = np.minimum(gain*px,np.maximum(255.-px,0.))*protect
    chosen=None
    if local is not None:
        chosen=(local[0]>lift)&(lift<.01)
        lift=np.maximum(lift,local[0])
        passed+=local[1]
    return y,x,lift,passed,chosen


def refine(raw,base,win,bar,keep,alpha,grid,limit,report,*,contour=None,local_samples=None):
    report.update(segment_pixels=0,segment_windows=0,segment_sides=0)
    if contour is None:
        # 历史 v1.5、v1.6 批次沿用当时的矩形采样条件。
        if not .12<alpha<.86 or min(bar[-2:])<14. or max(bar[-2:])<40.:
            return base
        if 'edge_fit_px' not in report or not report.get('period_detected_px'):
            return base
    elif not 0.<alpha<1.:
        return base
    src = np.ascontiguousarray(base,dtype='f')
    if contour is None:
        sides = _profile(src.shape,bar)
        angle = np.deg2rad(bar[2])
        c,s = np.cos(angle),np.sin(angle)
        axes = ((-s,c),(-c,-s),(s,-c),(c,s))
        segments = ((d,sides[k-1],bar[3+k%2],axes[k],None,None) for k,d in enumerate(sides)
                    if bar[3+k%2]>=40.)
    else:
        depth = contour.depth
        if depth is None:
            sides = _profile(src.shape,bar)
            depth = np.minimum.reduce(sides)
        def sample_fields(e):
            # 能完整容纳原测光窗的矩形沿用相同的亚像素坐标、折组和端点保护。
            if (bar is not None and grid is not None and e.length>=40.
                    and bar[4-e.index%2]>=2.*(4.8+2.)):
                return sides[e.index],sides[e.index-1],e.length,e.normal,None,e
            return depth,None,e.length,e.normal,e,e
        segments = map(sample_fields,contour.sides)
    valid = np.zeros(src.shape,'uint8')
    valid[keep] = 1
    inside = (valid>0) & (win>0)
    if contour is None and limit is not None:
        inside &= limit>0
    valid = cv2.erode(valid,np.ones((5,5),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    span = float(np.clip(21.*grid.period,48.,88.)) if grid is not None else 48.
    smooth = cv2.blur(src,(5,5))
    spread = np.sqrt(np.maximum(0.,cv2.blur(src*src,(5,5))-smooth*smooth))
    out = base.copy()
    for d,along,length,axis,edge,strip in segments:
        shift=report['edge_fit_px'][strip.index][0] if bar is not None and strip is not None and 'edge_fit_px' in report else 0.
        result = _edge(raw,src,inside,valid,d,along,length,axis,alpha,span,smooth,spread,edge,grid is None,strip,grid.period if grid is not None else 3.,grid,shift)
        if result is None:
            continue
        y,x,lift,n,chosen = result
        if limit is not None:
            lift *= limit[y,x]
        new = np.minimum(255.,base[y,x]+lift)
        changed = np.rint(new)!=np.rint(base[y,x])
        if not changed.any():
            continue
        if chosen is not None and local_samples is not None:
            take=chosen&changed
            if np.any(take):
                local_samples.append((y[take],x[take]))
        out[y[changed],x[changed]] = new[changed]
        report['segment_pixels'] += int(changed.sum())
        report['segment_windows'] += n
        report['segment_sides'] += 1
    return out
