"""2.6 用框外同相网纹标定透过率。在未参与拟合的边段验证后，才替换窄带反算。"""
import numpy as np
from engine55 import cdf
from local_screen import unit
from screen_tone import _profile


def _solve(X,y,w,penalty):
    h=X.T*w
    return np.linalg.solve(h@X+np.diag(penalty),h@y)


def _reference(x,y,u,d,obs,fit):
    """只从框外估计纸面和相位。拟合值用于测光，不作为输出像素。"""
    outer=(d< -2.45)&(d> -12.)
    if outer.sum()<110:return
    p,q=(2*np.pi*np.asarray(fit.waves))@np.stack([x,y])
    fields=[np.ones_like(u),u,u*u,d/10.]
    ridge=[.01,.25,1.,4.]
    for i,j in ((1,0),(0,1),(1,1),(1,-1),(2,0),(0,2),(1,2),(1,-2),(2,1),(2,-1),(3,0),(0,3)):
        a=i*p+j*q
        co,si=np.cos(a),np.sin(a)
        fields.extend([co,si])
        ridge.extend([.12 if i*i+j*j==1 else 2.]*2)
        if i*i+j*j==1:
            fields.extend([co*u,si*u])
            ridge.extend([1.,1.])
    h=np.stack(fields,axis=1)
    X=h[outer]
    val=obs[outer]
    weights=unit((val-10.)/40.)
    for cap in (35.,18.,10.):
        beta=_solve(X,val,weights,ridge)
        residual=val-X@beta
        weights=1./(1.+(residual/cap)**2)
    scale=float(np.median(abs(residual)))
    if scale>11. or min(np.hypot(*beta[4:6]),np.hypot(*beta[8:10]))<6.:return
    dc=h[:,:4]@beta[:4]
    ref=(h@beta).clip(0.,255.)
    return ref,dc,scale


def _contrast(obs,ref,dc,d,alpha):
    # 透过率已稳定的内侧仅用于测量振幅和灰度差，防止把对比度变化当作边缘位移。
    core=(d>3.)&(d<9.)&(ref>42.)&(ref<245.)&(dc>75.)
    if core.sum()<55:return
    y=obs[core]/(1.-alpha)-ref[core]
    x=ref[core]-dc[core]
    if np.std(x)<10.:return
    X=np.stack([np.ones_like(x),x],axis=1)
    w=np.ones_like(y)
    for cap in (28.,14.,9.):
        b,g=_solve(X,y,w,[10.,7000.])
        residual=y-b-g*x
        w=1./(1.+(residual/cap)**2)
    noise=np.median(abs(residual))
    # 波峰外溢或采样起伏会提高单点残差。长边有足够同相样本时改用均值不确定度。
    if abs(b)>17. or abs(g)>.7:return
    if noise>14.:
        limit=min(26.,.69*x.std()+2.,1.18*np.sqrt(len(x)))
        if noise>limit:return
        # 确认多个距离带的振幅方向与框外网格一致。
        for part in np.array_split(np.argsort(d[core]),3):
            a,bv=x[part],(y+x)[part]
            if np.dot(a-a.mean(),bv-bv.mean())<.48*len(a)*max(1.,a.std()*bv.std()):return
    return np.array([b,g]),noise


def _geometry(d,u,prior,param):
    # 以 2.5 的标定值为先验。允许轻微角度误差、内外侧不同的扩散宽度和窄肩。
    x=d-prior[0]-param[0]-param[1]*u
    blend=np.tanh(x/.39)
    shape=prior[1]+param[2]+param[3]*blend
    width=shape.clip(.29,1.12)
    z=x/width
    shoulder=np.exp(-.5*((x-.99)/.59)**2)
    m=cdf(z)+param[4]*shoulder
    derivative=.39894228*np.exp(-.5*z*z)/width
    grad=derivative*(1.-z*param[3]*(1.-blend**2)/.39)-param[4]*shoulder*(x-.99)/.59**2
    jac=np.stack([-grad,-grad*u,-derivative*z,-derivative*z*blend,shoulder],axis=1)
    return m.clip(0.,1.105),jac


def _fit(d,u,obs,ref,drift,alpha,prior,valid):
    # 在观测域拟合。几何覆盖 m 下，模型为 (1-αm) × (框外亮度 + m × 内外差异)。
    p=np.zeros(5)
    reliability=unit((ref-35.)/60.)*unit((258.-ref)/21.)*valid
    for cap in (25.,13.,8.,6.):
        m,jac=_geometry(d,u,prior,p)
        err=obs-(1.-alpha*m)*(ref+drift*m)
        design=jac*((1.-2*alpha*m)*drift-alpha*ref)[:,None]
        w=reliability/(1.+(err/cap)**2)
        step=_solve(design,err+design@p,w,[1800.,4500.,3500.,3000.,11500.])
        p+=np.clip(step-p,-.21,.21)
        bound=np.array([.36,.42,.32,.29,.105])
        p=np.clip(p,-bound,bound)
    return _geometry(d,u,prior,p)[0],p


def _edge(obs,base,x,y,along,d,length,alpha,fit,prior):
    u=2.*along/length-1.
    pattern=_reference(x,y,u,d,obs,fit)
    if pattern is None:return
    ref,dc,noise=pattern
    inner=_contrast(obs,ref,dc,d,alpha)
    if inner is None:return
    (bias,gain),inner_noise=inner
    idx=np.flatnonzero((d> -1.75)&(d<2.9))
    if len(idx)<85:return
    d,u,obs,base,ref,dc=(v[idx] for v in (d,u,obs,base,ref,dc))
    drift=bias+gain*(ref-dc)
    active=unit((dc-66.)/54.)*unit((base-36.)/42.)*unit((ref-36.)/42.)
    active/=1.+(abs(ref-base)/(32.+noise))**4
    useful=(active>.42)&(ref<248.)
    if useful.sum()<70:return
    folds=(np.floor(along[idx]/max(7.,length/10.)).astype(int)%2)
    if min(np.sum(useful&(folds==k)) for k in (0,1))<29:return
    scatter=max(noise,inner_noise)
    # 观测起伏明显时，对已经降噪的值施加新旧透过率之比。避免把原始颗粒重新放大。
    preserve=unit((scatter-10.)/6.)
    prior_trans=1.-alpha*cdf((d-prior[0])/prior[1])
    filtered_obs=obs+preserve*(base*prior_trans-obs)
    def candidate(w):
        m,p=_fit(d,u,obs,ref,drift,alpha,prior,active*w)
        inv=filtered_obs/np.maximum(1.-alpha*m,.07)
        value=(inv-m*(bias-gain*dc))/(1.+m*gain)
        delta=np.clip(value.clip(0.,255.)-base,-28.,28.)
        return delta,p
    # 交错留出整段而不是随机像素，避免相邻像素让验证结果偏乐观。
    gains=[]
    for fold in (0,1):
        delta,_=candidate(folds!=fold)
        hold=useful&(folds==fold)
        old=base[hold]-ref[hold]
        new=old+delta[hold]
        improvement=float(np.mean(np.clip(abs(old)-abs(new),-12.,12.)))
        if scatter>10.:
            # 颗粒明显时还要核验各个距离带的整体偏色，不允许以大片偏亮换取平均值下降。
            if improvement<-.12:return
            band=np.clip(np.floor((d[hold]+1.)/.75).astype(int),0,4)
            counts=np.bincount(band)
            def profile_err(err):
                sums=np.bincount(band,weights=err.clip(-30.,30.))
                return np.sum(abs(sums[counts>=9]))/len(err)
            improvement+=.82*(profile_err(old)-profile_err(new))
        gains.append(float(improvement))
    if min(gains)<.06 or np.mean(gains)<.25+.022*(noise+inner_noise):return
    change,p=candidate(1.)
    # 真实的墨线或阴影也可能横贯整条边。用一个错误的乘性模型消去它时，
    # 亮点会系统性地过亮，而暗点依然偏暗。此时即使平均误差下降也拒绝。
    pos=d-prior[0]-p[0]-p[1]*u
    residual=base+change-ref
    check=useful&(pos>0.)&(pos<1.55)&(abs(residual)<22.)
    if check.sum()<20:return
    phase=(ref-dc)[check]
    spread=float(phase.std())
    if spread<10.:return
    slope=float(np.mean(residual[check]*(phase-phase.mean()))/spread)
    if slope>1.55 or slope< -3.5:return
    strength=unit((min(gains)+.38)/1.12)*unit((np.mean(gains)+.5)/1.55)
    strength*=unit((1.55-slope)/.68)
    if scatter>13.:
        # 颗粒强时，原亮度差也须和透过率误差同向。单纯的灰色线条
        # 通常只带来亮度偏移，不会按网点明暗比例改变。
        before=(base-ref)[check].clip(-25.,25.)
        trend=np.mean(before*(phase-phase.mean()))/spread
        score=np.sign(before.mean())*trend
        if score<=0. or abs(before.mean())<1.35:return
        strength*=unit(score/.85)*min(1.,12./scatter)
        change=np.clip(change,-10.,10.)
    mix=strength*active*unit((d+1.75)/.87)*unit((2.9-d)/1.36)
    return idx,mix*change,dict(shift_px=round(float(p[0]),4),tilt_px=round(float(p[1]),4),
        widths_px=[round(float(v),4) for v in np.clip(prior[1]+p[2]+np.array([-p[3],p[3]]),.29,1.12)],
        shoulder=round(float(p[4]),4),holdout=[round(g,3) for g in gains],phase_error=round(slope,3))


def refine(raw,base,win,bar,keep,alpha,fit,report):
    report.update(inverse_sides=0,inverse_pixels=0,inverse_profiles=[])
    if not .12<alpha<.86 or min(bar[-2:])<12. or 'edge_fit_px' not in report:
        import pixel_trace
        pixel_trace.reason('edge_inverse','geometry')
        return base
    sides=_profile(raw.shape,bar)
    valid=np.zeros(raw.shape,bool)
    valid[keep]=True
    out=base.copy()
    for k,d in enumerate(sides):
        length=bar[3+k%2]
        if length<34.:continue
        along=sides[k-1]
        region=valid&(d> -12.)&(d<9.)&(along>3.)&(sides[(k+1)%4]>3.)&(sides[(k+2)%4]>3.)
        y,x=np.nonzero(region)
        if len(x)<240 or len(x)>65000:continue
        result=_edge(raw[y,x],base[y,x],x,y,along[y,x],d[y,x],length,alpha,fit,report['edge_fit_px'][k])
        if result is None:continue
        idx,delta,params=result
        a,b=y[idx],x[idx]
        # 只在原有覆盖区内生效。线稿和轮廓拐角不做外推。
        taper=unit((np.minimum(along[a,b],length-along[a,b])-3.)/4.)
        nxt=np.clip(base[a,b]+delta*taper*(win[a,b]>0),0.,255.)
        count=int(np.count_nonzero(np.rint(nxt)!=np.rint(base[a,b])))
        if not count:continue
        out[a,b]=nxt
        report['inverse_sides']+=1
        report['inverse_pixels']+=count
        report['inverse_profiles'].append(dict(side=k,pixels=count,**params))
    return out
