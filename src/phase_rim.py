"""在分段反算未覆盖之处，用两侧同相位观测校正明暗带和网点振幅。"""
import cv2
import numpy as np
from local_screen import unit, _measure
from phase_screen import offsets
from screen_tone import _profile


def _pairs(a, valid, sides, side, y, x, shifts, tone, amp, quality, noise):
    # 相反位移成对取样以抵消一阶相位误差。样本必须分别落在内外两侧，
    # 且完整避开四角、图像外部、其他边和待校正带。
    d = sides[side]
    h,w = a.shape
    den,outer,inner = (np.zeros(len(y),'f') for _ in range(3))
    for dx,dy,error in shifts:
        if abs(dx)>=w or abs(dy)>=h:
            continue
        normal = dx*(d[1,1]-d[1,0])+dy*(d[1,1]-d[0,1])
        if abs(normal)<3.:
            continue
        if normal<0:
            dx,dy = -dx,-dy
        ok = (x>=abs(dx)) & (x<w-abs(dx)) & (y>=abs(dy)) & (y<h-abs(dy))
        i = np.flatnonzero(ok)
        if not len(i):
            continue
        yo,xo = y[i]-dy,x[i]-dx
        yi,xi = y[i]+dy,x[i]+dx
        p,q = (yo,xo),(yi,xi)
        use = valid[p] & valid[q] & (d[p]<-2.25) & (d[q]>3.)
        for k in ((side+1)%4,(side-1)%4,(side+2)%4):
            use &= (sides[k][p]>1.5) & (sides[k][q]>2.)
        if not use.any():
            continue
        va,vb = a[p],a[q]
        contrast = .5*(amp[p]+amp[q])
        rough = np.minimum(32.,.5*(noise[p]+noise[q]))
        # 纹理越强，允许的亮度波动越大，但应当仍具有相同网格和相近振幅。
        coherent = unit((np.minimum(quality[p],quality[q])-.08)/.32)
        coherence = 1.-unit((contrast-9.)/18.)*(1.-coherent)
        limit = 14.+.32*contrast+1.35*rough
        wt = use*coherence*unit((limit-abs(tone[p]-tone[q]))/(.55*limit))
        wt *= unit((12.+.7*contrast-abs(amp[p]-amp[q]))/(6.+.4*contrast))
        wt *= unit((40.+.72*contrast+1.6*rough-abs(va-vb))/(20.+.32*contrast))
        wt *= np.exp(-34.*np.dot(error,error)-.003*(dx*dx+dy*dy))
        outer[i] += va*wt
        inner[i] += vb*wt
        den[i] += wt
    safe = np.maximum(den,1.e-6)
    return .5*(outer+inner)/safe,den,outer/safe,inner/safe


def _model(x,y,t,d,a,grid):
    """用窄带两侧的样本拟合底色、渐变及网格。中央待修区域不参与拟合。"""
    cols = [np.ones_like(t), (t-t.mean())/max(np.ptp(t),1.), d/5.]
    f,g = np.asarray(grid.waves)
    for fx,fy in (f,g,f+g,f-g):
        phase = 2.*np.pi*(fx*x+fy*y)
        cols.extend((np.sin(phase),np.cos(phase)))
    mat = np.stack(cols,axis=1)
    ref = (d< -1.55)|(d>2.45)
    if min((d< -1.55).sum(),(d>2.45).sum())<len(cols):
        return
    weight = ref.astype(float)
    # 加一个很小的正则项，容忍整数周期下重合的谐波。
    ridge = np.diag([.001]+[.22]*(len(cols)-1))
    # 连续墨线横穿参考带时，成对位移已不足。先用其余相位估计亮度，
    # 只有位于同一侧、成片且比模型预测明显深的样本才从法向参考中排除。
    dark = ref & (a<44.)
    clear = ref & ~dark
    if (dark.sum()>=max(5,.08*ref.sum()) and
            min(np.sum(clear&(d<0)),np.sum(clear&(d>0)))>=len(cols)):
        probe = mat[clear]
        guess = np.clip(mat@np.linalg.solve(probe.T@probe+ridge,probe.T@a[clear]),0.,255.)
        scatter = np.median(abs(guess[clear]-a[clear]))
        ink = dark & (guess-a>max(56.,4.*scatter))
        same = max(np.sum(ink&(d<0)),np.sum(ink&(d>0)))
        # 深网点本身与同相位的预测一致。拒绝低调子或模型不能可靠解释的样本。
        if same>=max(5,.07*ref.sum()) and scatter<12. and np.median(guess[clear])>108.:
            ref = ref & ~ink
            weight = ref.astype(float)
    for _ in range(2):
        wt = mat.T*weight
        coef = np.linalg.solve(wt@mat+ridge,wt@a)
        pred = np.clip(mat@coef,0.,255.)
        err = pred-a
        scatter = max(2.,1.48*np.median(abs(err[ref])))
        weight = ref/(1.+(err/(2.*scatter+5.))**2)
    return pred,err,scatter,coef


def _projected_reference(x,y,t,d,a,grid):
    model = _model(x,y,t,d,a,grid)
    if model is None:
        return
    pred,err,scatter,coef = model
    # 高散差处将测量带收向内侧，减少最外层半透明像素对亮度的干扰。
    rough = unit((scatter-6.)/11.)
    mid = (d>=.22+.21*rough)&(d<1.68)
    # 检查局部未遮挡背景的起伏，交错小段需独立支持同向偏差。
    limit = np.clip(23.+1.2*scatter,32.,75.)
    err = np.clip(err,-limit,limit)
    wt = unit((pred-52.)/52.)*unit((a-30.)/43.)
    wt *= unit((limit*1.95-abs(pred-a))/(limit*.8))
    fold = (np.floor((t-t.min())/grid.period).astype(int)%2)==0
    def mean(w,z=err):
        return (w@z)/max(.001,w.sum())
    support = wt*mid
    if support.sum()<4.:
        return
    signal = mean(support)
    a1,a2 = mean(support*fold),mean(support*~fold)
    hi = unit((pred-coef[0]+10.)/25.)
    bright,dim = mean(support*hi),mean(support*(1.-hi))
    noise = scatter/np.sqrt(support.sum())
    # 以相邻外带、内带各自为参照。外侧和内侧同时较亮时，窄谷比绝对灰度可靠。
    flank = max(mean(wt*((d> -1.75)&(d<-.25))),mean(wt*((d>1.85)&(d<3.35))))
    dip = signal-np.clip(flank,-5.,12.)
    strength = unit((signal-3.-.66*noise)/(4.+.36*noise))
    strength *= unit((dip-3.-.7*noise)/(4.+.4*noise))
    strength *= unit((min(a1,a2)-1.-.12*noise)/(3.+.32*noise))
    strength *= unit((support.sum()-4.)/12.)*unit((np.ptp(t)-5.)/8.)
    strength *= unit((68.-abs(coef[2]))/38.)
    # 单条细线在中心很暗，向内很快消失。真实的覆盖误差还应延伸到内侧。
    shoulder = mean(wt*((d>.86)&(d<1.72)))
    center = mean(wt*((d>-.45)&(d<.53)))
    strength *= unit((shoulder-.48*max(0.,center)-2.)/5.)
    # 清楚的网纹可用明暗相位分辨乘性衰减和原生阴影。对残差很大的网纹，
    # 不再依赖极少数的暗相位，改用两侧亮度和沿边一致性。
    texture = np.linalg.norm(coef[3:7])*.707
    coherent = unit((texture-10.)/12.)
    tilt = unit((bright-dim-1.4)/3.5)
    patterned = unit((bright-2.-.32*noise)/(4.+.3*noise))*max(rough,tilt)
    # 局部确实没有网格时，保留跨边的灰度台阶、浅阴影及噪声区域。
    plain = unit((11.-scatter)/6.)*unit((signal-13.)/4.)*unit((12.-abs(coef[2]))/6.)
    strength *= coherent*patterned+(1.-coherent)*plain
    strength *= unit((strength-.12)/.23)
    if strength>0.:
        return pred,wt,strength,scatter,texture


def _curve(pos,t,px,ref,confidence,noise,amp,period,projection=None):
    # 将窄带按距边位置分层，每层同时检验两组交错的局部观测。
    nodes = np.arange(-1.,3.01,.5)
    folds = (np.floor(t/max(2.,period)).astype(int)%2)==0
    window = np.maximum(0.,1.-abs(nodes[:,None]-pos)/.85)
    weights = window*confidence
    total = weights.sum(axis=1)
    fraction = total/np.maximum(1.,window.sum(axis=1))
    effective = total**2/np.maximum(.001,(weights*weights).sum(axis=1))
    residual = ref-px
    scatter = np.minimum(26.,noise)
    cap = (np.clip(23.+1.2*noise,32.,75.) if projection is not None
           else 32.+1.8*scatter+.18*amp)
    residual = np.clip(residual,-cap,cap)
    def profile(q):
        return q@residual/np.maximum(1.e-5,q.sum(axis=1))
    a,b = profile(weights*folds),profile(weights*(~folds))
    signal = profile(weights)
    if projection is not None:
        # 相位拟合已在交错子段验证一致性。每个距离带按有效样本数衰减。
        return np.clip(signal,0.,24.)*unit((effective-1.)/4.)*projection
    local = weights@scatter/np.maximum(total,.001)
    scale = local/np.sqrt(np.maximum(1.,effective))
    agreement = unit((11.+2.*scale+.22*np.maximum(signal,0.)-abs(a-b))/(7.+scale))
    trust = unit((fraction-.07)/.25)*unit((effective-4.)/7.)*agreement
    trust *= unit((np.minimum(a,b)-.55*scale-1.)/(3.+scale))
    # 弱纹理中难以区分浅阴影和遮罩。要求明显超过两侧噪声的持续暗带。
    texture = float(np.dot(confidence,amp)/max(1.,confidence.sum()))
    floor = 5.+(1.-unit((texture-9.)/17.))*(10.+.8*np.median(scale[2:7]))
    if np.max(signal[2:7]*trust[2:7])<floor:
        return
    # 暗线需要至少两个邻近的距离带共同支持。保留形状独立的原生细线。
    lift = np.clip(signal-.25*scale,0.,45.)*trust
    if (lift[1:7]>2.).sum()<2:
        return
    return lift


def _edge(a,valid,active,sides,k,length,shifts,tone,amp,quality,noise,period,
          edge=None,depth=None,grid=None,shift=0.):
    if edge is None:
        d,along = sides[k],sides[k-1]
        y,x = np.nonzero(active & (d> -1.45) & (d<3.) & (along>4.) & (along<length-4.))
        if len(x)<40:
            return
        order = np.argsort(along[y,x])
        y,x = y[order],x[order]
        pos,t = d[y,x],along[y,x]
        ends = np.minimum(t,length-t)
    else:
        sel = edge.targets(active)
        if not sel.any():
            return
        y,x,pos,t,ends = (v[sel] for v in (edge.y,edge.x,edge.d,edge.t,edge.end))
    px = a[y,x]
    # 自定义内框没有平行对边保证。若内部净距不足约一个半周期，
    # 同相位位移也容易跨越对边。这两种情况下直接使用该线段的相位拟合。
    project = edge is not None and (depth is not None or edge.d.max()<1.45*period)
    if not project:
        ref,mass,outside,inside = _pairs(a,valid,sides,k,y,x,shifts,tone,amp,quality,noise)
        local_amp = amp[y,x]
        scatter = noise[y,x]
        conf = unit(mass/1.15)*unit((ref-42.)/56.)
        conf *= unit((px-22.)/46.)
        # 深色像素及与同相位邻居明显不符的笔画不参与测量。
        conf *= unit((92.+.4*local_amp-abs(px-ref))/25.)
        # 连续暗影也会造成平均灰度下降。密网点须同时在亮相位看到暗缺口，
        # 并比较外侧响应，防止把沿边界延伸的真实灰带抹掉。
        pattern = unit((local_amp-.10*tone[y,x])/14.)*unit((quality[y,x]-.08)/.28)
        dense = pattern*conf
        # 在估算修正曲线之前，按本段能否取得足够的同相位配对选择参照。
        # 成对位移跨出窄框时，从实际边段内外的同一频率拟合相位。两种取样互斥。
        sparse = dense.sum()<max(12.,.075*len(px))
        if sparse and edge is None:
            return
        residual = np.clip(ref-px,-55.,55.)
        core = (pos>=0.) & (pos<1.15)
        bright = dense*core*unit((ref-tone[y,x])/21.)
        outer = dense*(pos<-.08)
        def mean(q):
            return float(np.dot(q,residual)/max(1.,q.sum()))
        bias = mean(bright)
        evidence = unit((bias-2.)/4.)*max(unit((1.-mean(outer))/3.),unit((bias-7.)/4.))
        # 同一条边可以穿过不同网纹，证据不充分的密网点区不带动相邻区。
        texture = unit((local_amp-8.)/15.)
        conf *= 1.-texture*(1.-unit(evidence/.20))
        project = sparse or np.sum(conf)<16.
    if project:
        if edge is None:
            return
        pos = pos-shift
        sy,sx,st,sd = edge.y,edge.x,edge.t,edge.d-shift
        samples = a[sy,sx]
        # 由 t 直接索引段内样本，保留窗外的邻域用于拟合，只有目标像素可写。
        indices = np.flatnonzero(sel)
        width = float(np.clip(8.*period,22.,46.))
        half = min(width,np.ptp(st))*.5
        count = max(1,1+int(np.ceil(2.5*(np.ptp(st)-width)/width)))
        centers = np.linspace(st[0]+half,st[-1]-half,count)
    else:
        width = min(length,float(np.clip(9.*period,22.,48.)))
        start = 0. if edge is None else max(0.,min(t[0]-width/2.,length-width))
        stop = length if edge is None else min(length,max(t[-1]+width/2.,width))
        count = 1+int(np.ceil(3.*max(0.,stop-start-width)/width))
        centers = np.linspace(start+width/2.,stop-width/2.,count)
    result = np.zeros_like(px)
    norm = np.zeros_like(px)
    hits = 0
    nodes = np.arange(-1.,3.01,.5)
    for mid in centers:
        bounds = (mid-width/2.,mid+width/2.)
        l,r = np.searchsorted(t,bounds)
        if r<=l or (not project and r-l<28):
            continue
        sl = slice(l,r)
        blend = unit(1.-2.*abs(t[sl]-mid)/width)
        if project:
            blend = np.maximum(.08,blend)
        norm[sl] += blend
        if project:
            lo,hi = np.searchsorted(st,bounds)
            part = slice(lo,hi)
            fit = _projected_reference(sx[part],sy[part],st[part],sd[part],samples[part],grid)
            if fit is None:
                continue
            pred,wt,trust,sigma,contrast = fit
            curve = _curve(sd[part],st[part],samples[part],pred,wt,sigma,contrast,period,trust)
            j = indices[sl]-lo
            residual = np.maximum(0.,pred[j]-px[sl]-1.)
            amount = np.minimum(24.,1.18*np.interp(pos[sl],nodes,curve))
            result[sl] += blend*wt[j]*np.minimum(residual,amount)
        else:
            curve = _curve(pos[sl],t[sl],px[sl],ref[sl],conf[sl],scatter[sl],local_amp[sl],period)
            if curve is None:
                continue
            result[sl] += blend*np.interp(pos[sl],nodes,curve)
        hits += 1
    if not hits:
        return
    if project:
        strength = unit((pos+.7)/.8)*unit((2.6-pos)/1.1)*unit((ends-1.25)/2.25)
        return y,x,strength*result/np.maximum(.001,norm),hits
    strength = unit((pos+1.45)/.8)*unit((3.-pos)/1.1)
    strength *= unit((np.minimum(t,length-t)-4.)/4.)
    strength *= 1.-texture*(1.-evidence)
    # 只改低于同相位参考的像素。框内纸色与框外不同，保留它们之间原有的台阶。
    target = ref+np.minimum(0.,.5*(inside-outside))*unit((pos+.5)/1.9)
    amount = result/np.maximum(1.,norm)
    # 可信相邻样本共同支持的大落差允许补偿额外残差，避免仅剩少量孤立暗点。
    allowance = unit((amount-10.)/16.)*np.clip(target-px-amount,0.,20.)*.68
    lift = strength*unit(conf/.66)*np.minimum(np.maximum(0.,target-px),amount+allowance)
    return y,x,lift,hits


def refine(prior,base,win,bar,keep,alpha,grid,limit,report,*,contour=None,local_samples=None):
    report.update(phase_edge_pixels=0,phase_edge_windows=0)
    shifts = offsets(grid,lite=True)
    if contour is None:
        if not .12<alpha<.86 or min(bar[-2:])<14. or max(bar[-2:])<40.:
            return base
        if 'edge_fit_px' not in report or not report.get('period_detected_px') or not shifts:
            return base
    a = np.ascontiguousarray(prior,dtype='f')
    valid = np.zeros(a.shape,'uint8')
    valid[keep] = 1
    active = (valid>0) & (win>0.)
    if limit is not None and contour is None:
        active &= limit>0.
    valid = cv2.erode(valid,np.ones((5,5),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    sides = _profile(a.shape,bar) if bar is not None else None
    quality,amp,tone,noise,_ = _measure(a,grid)
    radius = int(np.clip(np.ceil(grid.period),3,8))
    # 常规分段结果保留原有保护半径。局部取样和相位估计互为候选，
    # 同一像素均从 prior 出发，防止窄段遮蔽旁边可用的同相位配对。
    fixed = (base!=prior).astype('uint8')
    if local_samples:
        for coords in local_samples:
            fixed[coords]=0
    previous = cv2.dilate(fixed,np.ones((2*radius+1,)*2,'uint8'))>0
    out = base.copy()
    # 先测内外两侧的有符号残差。旧暗边估计与新提亮取较强者，不能叠加或覆盖压暗。
    if contour is not None and .12<alpha<.86:
        from phase_response import correct
        hits,up,down=correct(prior,out,contour,grid,active,limit,previous,
                             report.get('edge_fit_px') if bar is not None else None,_model,alpha)
        if hits:
            report.update(phase_edge_pixels=up+down,phase_edge_windows=hits,
                          phase_edge_down=down,phase_signed_windows=hits)
    if contour is None:
        fields = ((k,bar[3+k%2],None) for k in range(4) if bar[3+k%2]>=28.)
    else:
        fields = ((e.index,e.length,e) for e in contour.sides)
    for k,length,edge in fields:
        depth = contour.depth if contour is not None else None
        shift = report['edge_fit_px'][k][0] if bar is not None and 'edge_fit_px' in report else 0.
        result = _edge(a,valid,active,sides,k,length,shifts,tone,amp,quality,noise,grid.period,
                       edge,depth,grid,shift)
        if result is None:
            continue
        y,x,lift,hits = result
        lift[previous[y,x]] = 0.
        if contour is not None:
            lift *= unit(alpha/.24)*unit((1.-alpha)/.12)
        if limit is not None:
            lift *= limit[y,x]
        first = out[y,x]==base[y,x]
        new = np.maximum(out[y,x],np.minimum(255.,prior[y,x]+lift))
        changed = (lift>0.) & (np.rint(new)!=np.rint(out[y,x]))
        if not changed.any():
            continue
        out[y[changed],x[changed]] = new[changed]
        if local_samples:
            report['segment_pixels'] -= int(np.count_nonzero(changed&(base[y,x]!=prior[y,x])))
        report['phase_edge_pixels'] += int(np.count_nonzero(changed & first))
        report['phase_edge_windows'] += hits
    if contour is not None and report['phase_edge_pixels']:
        report['phase_edge_up']=report['phase_edge_pixels']-report.get('phase_edge_down',0)
    return out
