"""Sampling, opacity estimation and rectangular boundary inversion primitives."""
import math
import numpy as np
from ui_locale import tr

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



def invert(raw, sides, normals, mask, opacity, slope):
    """Common uncluttered baseline before split or screen-specific processing."""
    estimate = np.minimum(raw / (1. - opacity * mask), 255.)
    tone = mean(estimate)
    estimate += mask * np.clip(slope * (tone - 215), -4., 3.) * unit((tone - 90.) / 55.)
    estimate += seam_correction(estimate, sides, normals, mask)
    return estimate


def oversize(src,gray,result,weights,region,alpha,*,clip_outer=False):
    """大范围选择逐行分块执行，避免建立数百兆的浮点中间数组。"""
    import polyshape as poly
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
        if clip_outer and hasattr(region,"outline"):ok &= poly.raster(region.outline(),rows)
        if not np.any(ok):continue
        values=gray[rows][ok].astype(float)
        dif=np.rint(np.minimum(255.,values/(1-alpha*m[ok])))-values
        result[rows][ok]=np.clip(src[rows][ok].astype(float)+dif[:,None],0,255)
        weights[rows][ok]=m[ok]
