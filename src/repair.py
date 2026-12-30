"""页面测量、反算基础函数、逐框调度和最终合成。"""
import pixel_trace as audit
from ui_locale import tr
import math
import edge_clean
import chroma
import bookmode
import split_tone
import blend
import strokes
import polyshape as poly
import inner_tone, surfaces, classic55
import poly_tone
import numpy as np
from PIL import Image
SIGMA = 0.535
OFFSETS = [(j,i) for j in (-1,0,1) for i in (-1,0,1) if j or i]


def unit(a):
    return np.clip(a, 0., 1.)


def mean(a, radius=1):
    """用积分图做方窗平均，半径 1 对应网点的 3 像素周期。"""
    w = 2 * radius + 1
    t = np.pad(a, radius, mode='reflect')
    b = np.pad(t.cumsum(0).cumsum(1), ((1,0),(1,0)))
    return (b[w:,w:] - b[:-w,w:] - b[w:,:-w] + b[:-w,:-w]) / (w*w)


def std(a, r=1):
    return np.sqrt(np.maximum(0., mean(a*a,r) - mean(a,r)**2))


def cdf(z):
    # 近似高斯累积分布。
    return .5 + .5*np.tanh(.79788456*(z + .044715*z**3))


def geometry(shape, bar):
    x,y,deg,w,h = bar
    c,s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    row,col = np.ogrid[:shape[0],:shape[1]]
    u = (col+.5-x)*c + (row+.5-y)*s
    v = (row+.5-y)*c - (col+.5-x)*s
    sides = (v,w-u,h-v,u)
    normals = ((-s,c),(-c,-s),(s,-c),(c,s))
    # 用原始几何框的柔边作为修正范围，框外不扩张。
    def soft(d):
        t = (d/SIGMA).clip(-6.,6.)
        r = np.where(t>0,1.,0.)
        idx = np.abs(t)<6
        r[idx] = [.5+.5*math.erf(float(a)/math.sqrt(2)) for a in t[idx]]
        return r
    mask = soft(np.minimum(u,w-u))*soft(np.minimum(v,h-v))
    return sides, normals, np.where(mask>=.001,mask,0.)


def side_info(sides, normals):
    for i,(d,n) in enumerate(zip(sides,normals)):
        # 同相位取样。斜边的法向量在两个轴上都有明显分量时使用对角线。
        dx,dy = (int(3*np.sign(v)) if abs(v)>.45 else 0 for v in n)
        along = np.minimum(sides[i-1],sides[(i+1)%4])
        y,x = np.where((np.abs(d)<1.9) & (along>5.))
        yield y,x,dy,dx,d[y,x]


def exposure(raw, sides, normals, mask, prior):
    """从两侧网点均匀的配对样本估计每条色块的有效不透明度和灰度偏差。"""
    tone = mean(raw / (1 - prior*mask))
    samples = []
    for y,x,j,i,t in side_info(sides,normals):
        y,x = y[abs(t)<.68],x[abs(t)<.68]
        a,b,c,d = (tone[y+k*j,x+k*i] for k in (-2,-1,1,2))
        # 利用两边的局部斜率扣除部分自然渐变。排除跨越轮廓或高光的样本。
        center = (b+c)*.5
        err = c-b-.55*((b-a)+(d-c))
        w = unit((center-115)/50) / (1+((b-a)**2+(d-c)**2)/85)
        w *= 1/(1+(err/13)**4)
        samples.append(np.stack([center,err,w]))
    tone0,err,w = np.hstack(samples)
    # 数据不足时向初始参数收缩，避免狭窄区域把线稿当成亮度偏差。
    design = np.stack([tone0/210.,(tone0-215)/35.],axis=1)
    fit = np.zeros(2)
    for _ in range(4):
        weight = w/(1+((err-design@fit)/6.)**2)
        mat = design.T * weight
        fit = np.linalg.solve(mat@design+np.diag([35.,65.]), mat@err)
    alpha = np.clip(prior-(1-prior)*fit[0]/210.,max(.06,prior-.032),min(.95,prior+.032))
    slope = np.clip(-fit[1]/35.,-.08,.105)
    return alpha, slope


def refine_edges(raw, sides, normals, mask, alpha):
    """四条边独立拟合位置和模糊宽度。保留强线条，不将其作为拟合依据。"""
    initial = raw/(1-alpha*mask)
    low = mean(initial)
    out = np.ones_like(raw)
    params = []
    for d,(y,x,j,i,t) in zip(sides,side_info(sides,normals)):
        y0,x0,y1,x1 = y-j,x-i,y+j,x+i
        left,right = initial[y0,x0],initial[y1,x1]
        bg = .5*(left+right)
        obs = raw[y,x]
        wt = unit((bg-80)/90)/(1+((low[y0,x0]-low[y1,x1])/15)**2)
        wt /= 1+((left-right)/32)**2
        p = np.zeros(2)
        prior = np.diag([33000.,36000.])
        for _ in range(4):
            w = SIGMA+p[1]
            z = (t-p[0])/w
            residual = obs-bg*(1-alpha*cdf(z))
            deriv = bg*alpha*np.exp(-.5*z*z)/(w*math.sqrt(2*math.pi))
            jac = np.stack([deriv,deriv*z],1)
            jw = jac.T * (wt/(1+(residual/12)**2))
            p += np.linalg.solve(jw@jac+prior,jw@residual-prior@p)
            p = np.clip(p,[-.16,-.12],[.16,.12])
        out *= cdf(((d-p[0])/(SIGMA+p[1])).clip(-5.,5.))
        params.append((float(p[0]),float(SIGMA+p[1])))
    return np.where(mask>0,out,0.),params


def seam_correction(estimate,sides,normals,mask):
    """低频处理。仅用局部平缓的样本估计跨边界的台阶，向内平滑衰减。"""
    tone = mean(estimate)
    adjust = np.zeros_like(estimate)
    for d,(y,x,j,i,t) in zip(sides,side_info(sides,normals)):
        select = np.abs(t)<.65
        y,x = y[select],x[select]
        a,b,c,e = (tone[y+k*j,x+k*i] for k in (-2,-1,1,2))
        jump = (c-b) - .7*(b-a+e-c)
        w = unit((b-110.)/40.) / (1+((b-a)**2+(e-c)**2)/55)
        w /= 1+(jump/8)**2
        delta = np.clip((w@jump)/(w.sum()+28),-3.,3.)
        adjust -= delta*np.exp(-np.maximum(d,0.)/5.)
    return adjust*mask*unit((tone-75)/65.)/(1+(std(tone,2)/16.)**2)


def noise_scale(src, dist, step):
    """在平坦区域测量同相位亮度波动，控制降噪强度。"""
    y,x = np.where((dist>3.) & (src>80.))
    if len(y)<60:
        return 1.
    avg = mean(src)
    coords = [(y+step*j,x+step*i) for j,i in OFFSETS+[(0,0)]]
    tones = np.stack([avg[k] for k in coords])
    flat = tones.std(0)<7.
    if flat.sum()<50:
        return 1.
    spread = (np.stack([src[k] for k in coords])-tones).std(0)
    return float(np.clip(np.median(spread[flat])/7., .41, 1.22))


def phase_filter(src,mask,scale,step):
    """八个同相位参考块，按局部梯度和差异给权重。墨线附近保留源信号。"""
    change = np.zeros_like(src)
    weight = np.full_like(src,1.95/scale**.8)
    for j,i in OFFSETS:
        delta = np.roll(src,(step*j,step*i),axis=(0,1))-src
        mse = mean(delta*delta)
        shift = mean(delta)
        w = 1/(1+(mse/(470*scale**1.65))**2)/(1+(shift/(15*scale**.65))**4)/(1+(delta/(39*scale**.65))**4)
        change += w*delta
        weight += w
    return src + np.sqrt(mask)*change/weight


def match_dots(src,mask,dist,step):
    """分块做局部频谱匹配，只调整同周期的斜向网点，不移动相位。"""
    ref = (dist < -5.9) & (dist > -14)
    y,x = np.where((mask>0) | ref)
    n = 3*step
    r = n//2
    windows = np.lib.stride_tricks.sliding_window_view(src,(n,n))
    component,power,confidence,low,contrast = np.empty((5,len(y)),float)
    batch = max(128, 800000//(n*n))
    for cursor in range(0,len(y),batch):
        ii = slice(cursor,cursor+batch)
        blocks=windows[y[ii]-r,x[ii]-r]
        spec=np.fft.rfft2(blocks)/(n*n)
        low[ii]=spec[:,0,0].real
        plus,minus=spec[:,3,3],spec[:,-3,3]
        component[ii]=2*(plus*np.exp(2j*np.pi*2*r/step)+minus).real
        power[ii]=np.sqrt(2*(abs(plus)**2+abs(minus)**2))
        confidence[ii]=unit((power[ii]/(blocks.std((1,2))+.05)-.61)/.29)
        contrast[ii]=blocks.reshape(-1,3,step,3,step).mean((2,4)).std((1,2))
    confidence *= 1/(1+(contrast/6.)**3)
    confidence *= unit((low-110)/40)*unit((250-low)/14)
    # 各灰度段从遮罩外侧估计目标振幅。可信参考不足则不增强。
    bg = ref[y,x] & (confidence>.42)
    knots = np.arange(120,256,5)
    target,trust = [],[]
    for k in knots:
        vals = power[bg & (abs(low-k)<5.)]
        target.append(np.median(vals) if len(vals) else 0.)
        trust.append(unit((len(vals)-12)/85))
    amplitude = np.interp(low,knots,target)
    certainty = np.interp(low,knots,trust)
    gain = np.clip(amplitude/(power+.01)-1.,-.05,.12)
    corr = .93 * gain*confidence*certainty*component
    result = src.copy()
    result[y,x] += mask[y,x]*corr
    return result


def dense_screen(src,mask,dist,step,alpha):
    """高不透明度时优先采用同相位、两侧对称的样本。笔画或拐角不满足局部直线条件。"""
    strength=unit((alpha-.64)/.14)
    if not strength or not step:return src
    y,x=np.where(mask>0)
    center=src[y,x]
    t=dist[y,x]
    tone=mean(src)
    local=tone[y,x]
    inside=unit((t+1.55)/2.6)
    rim=unit((3.4-t)/2.4)
    weight=np.full_like(center,.45)
    correction=np.zeros_like(center)
    for j,i in ((step,0),(0,step),(step,-step),(step,step)):
        l,r=(y-j,x-i),(y+j,x+i)
        outer1,outer2=(y-2*j,x-2*i),(y+2*j,x+2*i)
        left,right=src[l],src[r]
        a,b,c,d=tone[outer1],tone[l],tone[r],tone[outer2]
        # 除去局部渐变后检查两侧亮度、网点和中心的残差，跨越真实墨线时降低权重。
        delta=.5*(left+right)-center
        shift=.5*(b+c)-local
        bend=(c-b)-.72*(b-a+d-c)
        cross=unit((abs(dist[l]-dist[r])-1.5)/2.5)
        w=1./(1.+(bend/25.)**2+((c-b)/36.)**2+((b-a-d+c)/24.)**2)
        w/=1.+(((left-b)-(right-c))/29.)**2
        w/=1.+(shift/(21.+5.*rim))**4+(delta/(40.+7.*rim))**4
        w*=1.+1.7*rim*cross
        weight+=w
        correction+=w*delta
    gain=strength*unit((local-39.)/53.)*(inside+.43*rim*(1.-inside))
    out=src.copy()
    out[y,x]+=gain*np.clip(correction/weight,-32.,32.)
    return out


def local_continuity(clean,dist,mask,scale,step):
    """边缘二次检查。只在两端同相位像素相符的方向上抑制压缩晕边。"""
    y,x = np.where((mask>0.) & (dist<4.5))
    strength = unit((dist[y,x]+1.7)/1.25) * unit((4.5-dist[y,x])/3.)
    tone = mean(clean)
    center = clean[y,x]
    total,adjustment = np.full_like(center,1.7),np.zeros_like(center)
    for dy,dx in ((0,step),(step,0),(step,step),(step,-step)):
        l,r = (y-dy,x-dx), (y+dy,x+dx)
        cross = unit((np.abs(dist[l]-dist[r])-1.5)/3.)
        err = (clean[l]+clean[r])*.5-center
        trend = tone[l]+tone[r]-2*tone[y,x]
        w = cross / (1+((clean[l]-clean[r])/19.)**2)
        w /= (1+(trend/11.)**2)*(1+(err/(14*scale+6))**4)
        total += w
        adjustment += err*w
    # 复测平坦边缘和外部的网点波动，分档尝试，避免在弱噪声区过度平滑。
    candidate = clean.copy()
    candidate[y,x] += strength*adjustment/total
    cy,cx = np.where(((np.abs(dist)<1.3)|((dist<-6)&(dist>-11))) &
                     (tone>140.) & (tone<241.))
    loc = [(cy+step*j,cx+step*i) for j,i in OFFSETS+[(0,0)]]
    flat = np.stack([tone[k] for k in loc]).std(0)<7.
    inner,outer = flat & (dist[cy,cx]>-2),flat & (dist[cy,cx]<-6)
    if inner.sum()<32 or outer.sum()<42:
        return clean
    source = np.stack([clean[k] for k in loc])
    target = np.median(source[:,outer].std(0))
    limit = unit((scale-.60)/.4)
    if target<.8 or limit<=0:
        return clean
    base = source[:,inner]
    delta = np.stack([candidate[k] for k in loc])[:,inner]-base

    def cost(factor):
        residual = np.median((base+factor*delta).std(0))
        return abs(residual-target)/target+.048*factor
    best = min((0.,.35*limit,.65*limit,limit),key=cost)
    return clean+best*(candidate-clean)



def screen_period(tile):
    """从邻域中多处采样谱峰，估计横纵像素重复间距。找不到可靠峰值则不增强网点。"""
    n=min(48,*tile.shape)
    if n<18:
        return 0
    window=np.outer(np.hanning(n),np.hanning(n))
    freq=np.abs(np.fft.fftfreq(n))
    fx,fy=np.meshgrid(freq,freq)
    valid=(np.maximum(fx,fy)>.115)
    diag=(np.abs(fx-fy)<1.6/n)&valid
    votes=np.zeros(9)
    for y in np.linspace(0,tile.shape[0]-n,5,dtype=int):
        for x in np.linspace(0,tile.shape[1]-n,5,dtype=int):
            a=tile[y:y+n,x:x+n]
            hp=a-mean(a)
            if hp.std()<1.5:
                continue
            power=np.abs(np.fft.fft2(hp*window))**2
            peaks=np.where(diag,power,0)
            row,col=np.unravel_index(int(peaks.argmax()),peaks.shape)
            f=(freq[row]+freq[col])*.5
            if f<.11:continue
            k=int(round(1/f))
            if not 2<=k<=8:continue
            band=(abs(fx-freq[col])<1.2/n)&(abs(fy-freq[row])<1.2/n)
            frac=power[band].sum()/(1.e-8+power[valid].sum())
            if frac>.10:
                votes[k]+=frac
    p=int(votes.argmax())
    return p if votes[p]>.82 and votes[p]>votes.sum()*.42 else 0


def opacity_prior(raw,sides,normals,seed):
    """从同一条边内外的成对样本估计透过率，不对手动值做自动改写。"""
    low=mean(raw)
    estimates=[]
    for y,x,j,i,t in side_info(sides,normals):
        keep=np.abs(t)<.70
        y,x=y[keep],x[keep]
        outer,inside=low[y-j,x-i],low[y+j,x+i]
        ratio=inside/np.maximum(1.,outer)
        ok=(outer>108)&(ratio>.08)&(ratio<.92)
        if seed is not None:
            ok&=abs(1-ratio-seed)<.105
        estimates.extend(1.-ratio[ok])
    if len(estimates)>=12:
        values=np.asarray(estimates)
        mid=np.median(values)
        stable=values[np.abs(values-mid)<.056]
        if len(stable)>max(8,len(values)*.38):
            return float(np.median(stable)),len(stable)
    return (.48 if seed is None else seed),0


def local_patch(gray,bar):
    """保留图框外侧的计算余量。边角处使用复制边界，写回时截到图像范围内。"""
    x,y,ang,w,h=bar
    c,s=math.cos(math.radians(ang)),math.sin(math.radians(ang))
    xx,yy=zip(*[(x+u*c-v*s,y+u*s+v*c) for u in (0,w) for v in (0,h)])
    x0,y0=int(math.floor(min(xx)))-32,int(math.floor(min(yy)))-32
    x1,y1=int(math.ceil(max(xx)))+32,int(math.ceil(max(yy)))+32
    a,b=max(0,x0),max(0,y0)
    e,f=min(gray.shape[1],x1),min(gray.shape[0],y1)
    if a>=e or b>=f:
        raise ValueError(tr('选区在图像之外，请检查坐标。'))
    roi=gray[b:f,a:e]
    crop=np.pad(roi,((b-y0,y1-f),(a-x0,x1-e)),mode='edge').astype(np.float64)
    region=np.s_[b:f,a:e]
    keep=np.s_[b-y0:f-y0,a-x0:e-x0]
    return crop,(x-x0,y-y0,ang,w,h),region,keep


def shade_samples(tone,sides,normals):
    """剖面采样。估计扣除天然渐变后，跨越一条边的低频偏差。"""
    profiles=[]
    for i,(d,(nx,ny)) in enumerate(zip(sides,normals)):
        along=np.minimum(sides[i-1],sides[(i+1)%4])
        y,x=np.where((abs(d)<=.5)&(along>5.))
        if not len(y):continue
        shift=np.arange(-8.,9.)-d[y,x,None]
        xx=x[:,None]+shift*nx
        yy=y[:,None]+shift*ny
        xi=xx.astype(int)
        yi=yy.astype(int)
        u,v=xx-xi,yy-yi
        z=(1.-v)*((1.-u)*tone[yi,xi]+u*tone[yi,xi+1])+v*((1.-u)*tone[yi+1,xi]+u*tone[yi+1,xi+1])
        a,b,c,e=[z[:,j:j+3].mean(1) for j in (0,3,11,14)]
        jump=c-b-.68*((b-a)+(e-c))
        w=1./(1.+((b-a)**2+(c-e)**2)/45.)
        w*=1./(1.+((c-b)/21.)**4)
        w*=unit((b-60.)/42.)*unit((c-60.)/42.)
        w/=1.+(z[:,:6].std(1)**2+z[:,-6:].std(1)**2)/45.
        profiles.append(np.stack([b,c,jump,w,np.full_like(a,i)],1))
    return np.vstack(profiles) if profiles else np.empty((0,5))


def balance_shading(src,sides,normals,dist,alpha):
    """只在有稳定网点的深色框中调整慢变的明暗，不直接平滑纹理。"""
    if np.max(dist)<8. or np.count_nonzero(dist>0)>180000:return src
    tone=mean(mean(src))
    table=shade_samples(tone,sides,normals)
    if len(table)<16:return src
    b,c,jump,w,index=table.T
    if w.sum()<12.:return src

    # 同一方向的跨边偏差必须在至少两条独立的边上出现，防止把单边的明暗渐变当作遮罩。
    mid=.5*(b+c)
    mass=w/(1.+(jump/15.)**2)
    support=np.bincount(index.astype(int),mass,minlength=4)
    evidence=np.bincount(index.astype(int),mass*jump,minlength=4)/np.maximum(1.,support)
    avg=mass@jump/max(1.,mass.sum())
    sign=np.sign(avg)
    if abs(avg)<2.0 or np.sum((support>4.)&(sign*evidence>1.5))<2:return src
    # 跨边差异对是否扣除自然梯度过于敏感时，保留原有结果。
    trend=mass@(c-b)/max(1.,mass.sum())
    if abs(trend-avg)>max(1.35,.30*abs(avg)):return src
    level=unit((abs(avg)-1.5)/1.5)*unit((mass.sum()-12.)/14.)*unit((alpha-.64)/.12)
    if level<=0.:return src
    knots=np.arange(40.,271.,10.)
    weights=w[:,None]*np.exp(-.5*((mid[:,None]-knots)/23.)**2)
    fit=np.full_like(knots,avg)
    for _ in range(4):
        trust=weights/(1.+((jump[:,None]-fit)/11.)**2)
        fit=(jump@trust+avg*2.)/(trust.sum(0)+2.)
    fit=np.clip(fit,-10.,10.)
    iy,ix=np.where(dist> -1.)
    low=tone[iy,ix]
    ramp=unit((dist[iy,ix]+1.)/5.)
    ramp=ramp*ramp*(3.-2.*ramp)
    corr=np.interp(low,knots,fit)
    # 暗部的量化阶跃与高光的裁切不满足同一线性模型，逐渐收小修正量。
    stable=unit((low-76.)/57.)*unit((244.-low)/29.)/(1.+(std(tone,2)[iy,ix]/26.)**2)
    local_check=np.ones(len(low))
    observed=np.zeros(len(low))
    quality=np.zeros(len(low))
    for i,d in enumerate(sides):
        depth=d[iy,ix]
        # 在内外已经趋于连续或偏差反向的局部，避免将别处的调整带到本处。
        near=np.flatnonzero((depth<15.)&(depth>=0.))
        if len(near):
            nx,ny=normals[i]
            sy,sx=iy[near],ix[near]
            outside=depth[near]+4.
            oy=sy-np.rint(ny*outside).astype(int)
            ox=sx-np.rint(nx*outside).astype(int)
            level_out=tone[oy,ox]
            residual=sign*(low[near]-level_out)
            certainty=unit((residual+2.)/5.)
            far=tone[sy-np.rint(ny*(outside+3)).astype(int),sx-np.rint(nx*(outside+3)).astype(int)]
            extra=tone[sy+round(ny*3),sx+round(nx*3)]
            delta=low[near]-level_out
            slope=level_out-far+extra-low[near]
            candidate=delta-.5*slope
            trust=1./(1.+((extra-low[near])**2+(far-level_out)**2)/85.)
            trust*=unit((17.-depth[near])/9.)/(1.+(delta/23.)**4)
            quality[near]+=trust
            observed[near]+=trust*np.clip(candidate,-12.,12.)
            smooth=unit((15.-depth[near])/9.)*unit((56.-abs(residual))/24.)
            local_check[near]=np.minimum(local_check[near],1.-smooth*(1.-certainty))
    def spatial(data,fill=0.):
        buf=np.full(src.shape,fill)
        buf[iy,ix]=data
        return mean(mean(buf,2),2)[iy,ix]
    blend=spatial(quality)
    corr=(.25*corr+spatial(observed))/(.25+blend)
    corr*=spatial(local_check,1.)
    corr+=.16*np.interp(low,knots,fit)*unit((190.-low)/25.)
    result=src.copy()
    result[iy,ix]-=corr*ramp*stable*level
    return finish_shading(result,dist,level)


def finish_shading(src,dist,level):
    # 在四边附近拟合低频过渡，保留网点分量。
    low=mean(src)
    z=mean(low)
    y,x=np.where((dist> -1.45)&(dist<4.5))
    weight=np.full(len(y),.22)
    correction=np.zeros(len(y))
    for j,i in [(0,3),(3,0),(2,2),(2,-2)]:
        left,right=(y-j,x-i),(y+j,x+i)
        a,b,c,d=z[y-j*2,x-i*2],z[left],z[right],z[y+j*2,x+i*2]
        across=unit((abs(dist[left]-dist[right])-2.)/2.8)
        err=(b+c)*.5-z[y,x]
        w=across/(1.+((b-a)**2+(c-d)**2)/190.+((c-b)/24.)**2)
        w/=1.+(err/17.)**4
        correction+=w*err
        weight+=w
    gain=unit((dist[y,x]+1.5)/1.3)*unit((4.5-dist[y,x])/3.)
    out=src.copy()
    gain*=unit((z[y,x]-52.)/54.)/(1.+(std(z,2)[y,x]/21.)**2)
    out[y,x]+=level*gain*np.clip(correction/weight,-10.,10.)
    return out



def residual_strip(tone,side,along,opposite,normal):
    """分别沿每条边测量缓慢明暗变化，屏蔽穿过轮廓或阴影分界的样本。"""
    y,x=np.where((abs(side)<.56)&(along>4.)&(opposite>4.))
    if len(y)<9:return
    nx,ny=normal
    depth=np.arange(-9.,10.)-side[y,x,None]
    xx=x[:,None]+nx*depth
    yy=y[:,None]+ny*depth
    i,j=xx.astype(int),yy.astype(int)
    dx,dy=xx-i,yy-j
    z=(1-dy)*((1-dx)*tone[j,i]+dx*tone[j,i+1])+dy*((1-dx)*tone[j+1,i]+dx*tone[j+1,i+1])
    a,b,c,d=[z[:,start:start+3].mean(1) for start in (1,4,12,15)]
    raw_jump=c-b
    # 两侧渐变的方向和大小用于判断亮差是否来自自然明暗。
    trend=(b-a)+(d-c)
    shift=raw_jump-.72*trend
    weight=1./(1.+((b-a)**2+(c-d)**2)/89.+(raw_jump/22.)**4)
    weight*=unit((np.minimum(b,c)-73.)/40.)
    weight/=1.+((np.ptp(z[:,:7],axis=1)/19.)**3+(np.ptp(z[:,12:],axis=1)/20.)**3)
    weight*=1./(1.+((z[:,7:12].min(1)-np.minimum(b,c))/21.)**4)
    weight*=unit((shift*raw_jump+4.)/10.)
    s=along[y,x]
    # 局部加权拟合，要求有足够多的相邻剖面给出同向证据。
    grid=np.arange(0,np.ceil(s.max())+4.,3.)
    # 将沿边权重分桶，再作短距离卷积，避免对长边建立二次规模的矩阵。
    points=np.rint(s/3.).astype(int)
    def gather(value):
        h=np.bincount(points,value,minlength=len(grid))
        g=np.exp(-.5*(np.arange(-6.,7.)/2.)**2)
        return np.convolve(np.pad(h,6),g,mode='valid')
    fit=np.zeros(len(grid))
    for _ in range(3):
        trust=weight/(1.+((shift-fit[points])/11.)**2)
        mass=gather(trust)
        fit=gather(trust*shift)/(mass+.75)
    confidence=unit((mass-.55)/2.6)
    if not confidence.any():return
    support=gather(trust*c)/np.maximum(mass,.0001)
    return grid,np.clip(fit,-7.,7.)*confidence,support


def refine_shading(src,sides,normals,dist,alpha,step):
    """将小幅低频修正加到原结果上，禁止改写墨线、强轮廓和遮罩外的像素。"""
    if step!=3:return src
    base=np.rint(np.clip(src,0.,255.))
    tone=mean(mean(base))
    _,_,residual,reliability,_=shade_samples(tone,sides,normals).T
    reliable=reliability/(1.+(residual/15.)**2)
    if reliable.sum()<12 or reliable@abs(residual)<2.*reliable.sum():return src
    y,x=np.where(dist>0.)
    low=tone[y,x]
    local=np.zeros(len(y))
    weights=np.zeros(len(y))
    checks=[]
    for i,d in enumerate(sides):
        axis=sides[i-1]
        profile=residual_strip(tone,d,axis,sides[(i+1)%4],normals[i])
        close=np.flatnonzero(d[y,x]<10.)
        if len(close):
            nx,ny=normals[i]
            sy,sx=y[close],x[close]
            depth=d[sy,sx]
            def at(t):
                return tone[sy+np.rint((t-depth)*ny).astype(int),sx+np.rint((t-depth)*nx).astype(int)]
            b,c=.5*(at(-3)+at(-6)),.5*(at(3)+at(6))
            gap=c-b
            # 已平衡或自然过渡的位置不能由另一侧的偏差覆盖。
            checks.append((close,depth,gap))
        if profile is None:continue
        grid,bias,shade=profile
        t=axis[y,x]
        depth=d[y,x]
        predicted=np.interp(t,grid,bias)
        w=np.exp(-.5*((depth-4.)/8.)**2)/(1.+((low-np.interp(t,grid,shade))/20.)**4)
        # 不把相邻梯度方向相反的亮差传播到已平衡的区域。
        near=np.flatnonzero(depth<16.)
        if len(near):
            nx,ny=normals[i]
            k=depth[near]+4.
            out=tone[y[near]-np.rint(k*ny).astype(int),x[near]-np.rint(k*nx).astype(int)]
            dy,dx=ny*(4.-depth[near]),nx*(4.-depth[near])
            center=tone[y[near]+np.rint(dy).astype(int),x[near]+np.rint(dx).astype(int)]
            residual=(.6*low[near]+.4*center-out)*np.sign(predicted[near])
            strength=unit((residual+1.)/5.)*unit((42.-np.abs(residual))/14.)
            predicted[near]*=strength+(1.-strength)*unit((depth[near]-10.)/6.)
        local+=predicted*w*1.25
        weights+=w
    if not weights.any():return src
    ramp=unit(dist[y,x]/3.25)
    field=np.zeros_like(src)
    guard=np.ones(len(y))
    for indices,depth,gap in checks:
        agreement=np.sign(local[indices])*gap
        trust=unit((agreement+.5)/4.)*unit((42.-abs(gap))/18.)
        guard[indices]=np.minimum(guard[indices],1.-unit((10-depth)/4.)*(1.-trust))
    field[y,x]=-local/np.maximum(1.,weights)*ramp*guard*unit((alpha-.64)/.12)
    field=mean(mean(field,1),1)
    # 检查高反差像素和边界。最靠近墨线的地方禁止修改。
    contrast=std(mean(base),1)
    protected=(dist<=0.)|(base<=48.)|(base>=249.)|(tone<72.)|(contrast>=14.)
    gain=unit((15.-contrast)/7.)*unit((tone-72.)/36.)
    # 只改低频明暗。相邻像素的修正量最多差一级，不在墨线和框外写入像素。
    delta=np.rint(np.clip(field*gain,-5.,5.))
    delta[protected]=0.
    for _ in range(5):
        hi=np.maximum.reduce([np.roll(delta,k,axis=a) for k in (-1,1) for a in (0,1)])
        lo=np.minimum.reduce([np.roll(delta,k,axis=a) for k in (-1,1) for a in (0,1)])
        limit=np.where(delta>0.,np.maximum(lo+1.,0.),np.minimum(hi-1.,0.))
        change=np.abs(delta)>np.abs(limit)
        if not change.any():break
        delta[change]=limit[change]
    return base+delta


def solve(raw,bar,prior,manual,step,fine=True,report=None,split=False,amount=100,legacy=None,refine_lines=100,calibrated=None,*,observe=None):
    if report is None:report={}
    sides,normals,window=geometry(raw.shape,bar)
    dist=np.minimum.reduce(sides)
    alpha,slope=exposure(raw,sides,normals,window,prior)
    if calibrated is not None:
        alpha,slope=calibrated,0.
    if manual is not None:
        alpha,slope=manual,0.
    if alpha==0:
        if observe:observe('inverse',raw)
        return raw.copy(),window,0.
    if split and not step and manual is None and calibrated is None:
        adjusted=split_tone.guard_opacity(raw,dist,alpha)
        if adjusted!=alpha:
            report['original_opacity']=float(alpha)
            alpha,slope=adjusted,0.
    mask,params=refine_edges(raw,sides,normals,window,alpha)
    inv=np.minimum(raw/(1.-alpha*mask),255.)
    tone=mean(inv)
    inv+=mask*np.clip(slope*(tone-215),-4.,3.)*unit((tone-90.)/55.)
    inv+=seam_correction(inv,sides,normals,mask)
    if observe:observe('inverse',inv)
    legacy_area=(dist>=-legacy) if legacy is not None else None
    if step:
        scale=noise_scale(inv,dist,step)
        clean=phase_filter(inv,mask,scale,step)
        clean=local_continuity(clean,dist,mask,scale,step)
        if alpha>.64:
            clean=dense_screen(clean,mask,dist,step,alpha)
        if step>=3:
            clean=match_dots(clean,mask,dist,step)
        if alpha>.64 and manual is None:
            before=clean
            clean=balance_shading(clean,sides,normals,dist,alpha)
            if fine and clean is not before:
                enhanced=refine_shading(clean,sides,normals,dist,alpha,step)
                if report is not None and enhanced is not clean:
                    changed=enhanced!=np.rint(np.clip(clean,0,255))
                    report['fine_pixels']=int(changed.sum())
                clean=enhanced
    elif split:
        clean=split_tone.restore_band(raw,inv,window,mask,sides,normals,params,alpha,report)
        if observe:observe('split_band',clean)
        if amount:
            extra=blend.finish(raw,clean,window,sides,normals,alpha,report)
            if observe:observe('split_blend',extra)
            if refine_lines and not report.get('detail_skipped'):
                extra=strokes.adjust(raw,extra,dist,window,alpha,report,sides,normals,refine_lines)
                if observe:observe('split_lines',extra)
            previous=np.where(legacy_area,clean,raw) if legacy is not None else clean
            clean=previous if report.get("detail_skipped") else previous+(extra-previous)*(amount/100.)
            if report.get('rim_candidates') or report.get('stroke_pixels'):
                window=np.where((window<=0)&(abs(clean-raw)>.01),.00016,window)
    else:
        # 无可靠网点时保留反算细节，不强行套用某个周期。
        clean=inv
    if legacy is not None and (step or not split or not amount):
        window=np.where(legacy_area,window,0.)
    baseline=np.where(window>0,clean.clip(0,255),raw)
    if observe and (step or (split and amount)):
        observe('split_merge',baseline)
    return baseline,window,float(alpha)


def _oversize(src,gray,result,weights,region,alpha):
    """大范围选择逐行分块执行，避免建立数百兆的浮点中间数组。"""
    c,u,v,w,h=region.box()[:5]
    Y,X=gray.shape
    ex=np.abs(u)*w*.5+np.abs(v)*h*.5
    a,b=np.maximum(0,np.floor(c-ex-3).astype(int))
    e,f=np.minimum((X,Y),np.ceil(c+ex+3).astype(int))
    for row in range(b,f,128):
        rows=np.s_[row:min(row+128,f),a:e]
        yy,xx=np.ogrid[row:min(row+128,f),a:e]
        dx,dy=xx+.5-c[0],yy+.5-c[1]
        m=cdf(np.clip((w*.5-abs(dx*u[0]+dy*u[1]))/SIGMA,-5,5))
        m*=cdf(np.clip((h*.5-abs(dx*v[0]+dy*v[1]))/SIGMA,-5,5))
        ok=(m>=.001)&(m>weights[rows])
        if hasattr(region,"outline"):ok &= poly.raster(region.outline(),rows)
        if not np.any(ok):continue
        values=gray[rows][ok].astype(float)
        dif=np.rint(np.minimum(255.,values/(1-alpha*m[ok])))-values
        result[rows][ok]=np.clip(src[rows][ok].astype(float)+dif[:,None],0,255)
        weights[rows][ok]=m[ok]


def restore(image,regions,split=True,blend_enabled=True,lines=True,classic=False,*,block_type=None,clean_strength=edge_clean.DEFAULT,surface=surfaces.DEFAULT,pipeline=surfaces.CURRENT_FLOW,algorithm=None):
    """同一参考框只测量一次。实际轮廓在合成时局部校正，外框始终只限制写回。"""
    from restore_flow import Frame, Options, process
    surfaces.check(surface)
    surfaces.check_flow(pipeline)
    if block_type is None:block_type='edge' if algorithm is None else 'uniform'
    options=Options(split,blend_enabled,lines,classic,clean_strength)
    if block_type not in ('uniform','edge'):raise ValueError(tr('无法识别色块类型。'))
    regions=tuple(regions)
    # UI, batch and CLI always supply the v2 plan. Retain the old Python
    # entry point for regression comparisons and readers of v1 metadata.
    v2=algorithm is not None
    if v2:
        import algorithms
        regions,surface=algorithms.resolve(regions,algorithm,surface)
    kinds=tuple('color' if getattr(r,'color_page',False) else
                'uniform' if v2 else bookmode.requested(r,block_type) for r in regions)
    if 'color' in kinds:
        import color_restore
        if audit.current.get() is None and all(k=='color' for k in kinds):
            return color_restore.restore(image,regions)
    regions=tuple(classic55.bounds_for_solver(r) if kind=='uniform' else r for r,kind in zip(regions,kinds))
    src=np.asarray(image.convert('RGB'))
    gray=np.asarray(image.convert('L'))
    result=src.copy()
    weights=np.zeros(gray.shape,np.float32)
    from halftone_pipeline import analyze_page
    plans,patterns=analyze_page(gray,regions,kinds,surface,by_algorithm=v2)
    if 'color' in kinds:palette=color_restore.Palette(src)
    out=[]
    contours=chroma.contours(regions)
    pending=[]
    trace=audit.current.get()
    # 每个框选择自己的类型。同页先验只在同类框间共享，合成仍保留原顺序和重叠权重。
    for r,kind,plan in zip(regions,kinds,plans):
        if kind=='color':
            if trace is not None and trace.index==len(out):
                trace.configure(kind)
                trace.begin(len(out),r,src,gray,weights,{},0)
            out.append(color_restore.write_region(src,palette,r,result,weights))
            if trace is not None:trace.end(result,weights)
            continue
        n,step=plan.samples,plan.step
        requested,fallback,grid,diagnostics=plan.settings
        uniform=kind=='uniform'
        seed=plan.reading.value
        if trace is not None:
            if trace.index==len(out):trace.configure(('flat' if requested=='flat' else 'grid') if v2 else kind)
            trace.begin(len(out),r,src,gray,weights,diagnostics,step)
            if trace.tracking:
                plan.describe(trace,r)
        report=dict(fine_pixels=0,surface_requested=requested,block_type_used=kind,
                    surface_used='screen' if step>0 else 'simple' if step<0 else 'flat',period_fallback=fallback)
        if v2:
            report['v2_algorithm']=requested
            report['edge_hint']=r.block_type_override or ('edge' if block_type=='edge' else None)
            report['block_type_used']='auto'
        if grid is not None:
            report.update(surface_used=requested,**grid.summary())
        if requested in surfaces.BALANCED:
            report.update(diagnostics)
            report['screen_route']={ 'screen':'5.5','smart':'2.2',surfaces.V23:'2.2',surfaces.V24:'2.4',surfaces.PREVIOUS:'2.5',surfaces.V26:'2.6',surfaces.V11:'phase',surfaces.V12:'continuous',surfaces.V13:'lite',surfaces.V14:'white',surfaces.V15:'rim',surfaces.V16:'phase_rim',surfaces.GRID:'paper' }.get(report['surface_used'],report['surface_used'])
        strength=0
        base_alpha=None
        area=chroma.snapshot(src,weights,contours[len(out)])
        if step<0:
            used=r.override if r.override is not None else seed
            if inner_tone.changed(r) or (uniform and (v2 or requested==surfaces.GRID) and used>0):
                inner_tone.commit(src,gray,result,weights,r,None,used,step,report)
            else:
                _oversize(src,gray,result,weights,r,used)
                if trace is not None and trace.tracking and trace.edged:
                    trace.record_rgb('edge_shape',trace.original,result[trace.region])
        else:
            frame=Frame(r,*local_patch(gray,r.rect()),weights,seed,step,grid,requested,uniform,report,options,
                        prior_samples=n,v2=v2,edge_hint=report.get('edge_hint'))
            if uniform and requested==surfaces.GRID:
                patterns.attach(frame,len(out),fallback)
            block=process(frame)
            used,strength,base_alpha=block.opacity,block.strength,block.base_opacity
            patch=(frame.region,block.pixels[frame.keep],block.coverage[frame.keep])
            inner_tone.commit(src,gray,result,weights,r,patch,used,step,report,clean_strength,grid)
            del frame, block, patch
        if not uniform and poly_tone.extended(r):
            inspect_extension=trace is not None and trace.tracking
            if inspect_extension:prior_rgb=result[trace.region].copy()
            report['expanded_pixels']=poly_tone.extend(src,gray,result,weights,r,used,strength if not step else 0,
                                                       used if base_alpha is None else base_alpha)
            if inspect_extension:trace.record_rgb('edge_extend',prior_rgb,result[trace.region])
        if used>0:
            chroma.record(pending,area,weights,len(out))
        if trace is not None:trace.end(result,weights)
        period = report.get('strip_period_px',round(step,4) if grid else int(max(0,step)))
        period = report.get('phase_match_period_px',period)
        period = report.get('line_period_px',period)
        out.append({**report,'opacity_used':round(float(used),6),'period_px':period,
                    'algorithm':'simple' if step<0 else ('halftone' if period else 'split' if report.get('split_strength') and used>0 else 'tone')})
    # 先完成全部重叠选区的灰度合成，再按最终归属校准。框外参照始终读取原图。
    for entry in pending:
        index=entry[0]
        if trace is not None and trace.index==index:trace.chroma_ran=True
        chroma.calibrate(src,gray,result,weights,entry,contours,regions[index],out[index])
    if trace is not None:trace.finish(result,weights)
    return Image.fromarray(result),out
