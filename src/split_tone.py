"""平涂图的边缘恢复。所有距离均为原图像素，算法只读取当前框附近的原始信号。"""
import numpy as np


def fade(value, low, high):
    t = np.clip((value-low)/(high-low), 0., 1.)
    return t*t*(3.-2.*t)


def sample(data, x, y):
    x = np.clip(x, 0., data.shape[1]-1.00001)
    y = np.clip(y, 0., data.shape[0]-1.00001)
    i, j = x.astype(int), y.astype(int)
    fx, fy = x-i, y-j
    return ((1.-fy)*((1.-fx)*data[j,i]+fx*data[j,i+1]) +
            fy*((1.-fx)*data[j+1,i]+fx*data[j+1,i+1]))


def guard_opacity(raw, dist, alpha):
    """窄框内若混入大量线稿，检测 5.5 的估计是否会把大片浅色直接推到 255。"""
    if alpha < .65 or dist.max() > 13:
        return alpha
    dark = raw[dist > 2.45]
    paper = raw[(dist < -3.) & (dist > -6.5)]
    if dark.size < 20 or paper.size < 20:
        return alpha
    # 明显超出正常半透明层范围的高亮前景不参与校准。
    ceiling = (1.-alpha)*255.
    plausible = dark[(dark > 8) & (dark < min(165., ceiling*2.4+12))]
    if len(plausible) < .62*len(dark) or np.mean(plausible > ceiling+5.) < .22:
        return alpha
    high = np.percentile(plausible, 92)
    bg = np.percentile(paper, 58)
    if bg < 150 or np.percentile(plausible, 20) > .70*high:
        return alpha
    return float(max(.35, min(alpha, 1.-high/(.94*bg))))


def empirical_profile(z, raw, paper, dark, good, fallback):
    """对齐多处剖面，按距离学习亮暗振铃。允许短距离超过两侧平台值。"""
    if good.sum() < 25:
        return fallback
    bins = np.arange(-1.6, 3.81, .2)
    ids = np.rint((z-bins[0])/.2).astype(int)
    ratio = (paper-raw)/np.maximum(paper-dark, 1.)
    values = np.full(len(bins), np.nan)
    for j in range(len(bins)):
        section = ratio[good & (ids==j)]
        if len(section) >= 3:
            values[j] = np.median(section)
    known = np.isfinite(values)
    if known.sum() < 6:
        return fallback
    fitted = np.interp(z, bins[known], values[known])
    return np.clip(fitted, fallback-.17, fallback+.18)


def quiet_points(out,dist,foreground):
    """压低平涂过渡带内的孤立亮点。穿过中心的连续细线和高光不变。"""
    y,x=np.nonzero((dist>2.) & (dist<6.) & (out>158.) & ~foreground)
    if not len(y):return 0
    offsets=((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))
    around=np.stack([out[y+j,x+i] for j,i in offsets])
    ref=np.median(around,axis=0)
    mad=np.median(abs(around-ref),axis=0)
    center=out[y,x]
    excess=center-ref
    continued=np.maximum.reduce([np.minimum(around[i],around[i+4]) for i in range(4)])
    clustered=np.sum(around>=ref+.48*excess,axis=0)
    strength=fade(excess,5.,11.)*fade(excess,28.,18.)*fade(mad,5.,2.)
    strength*=fade(continued-ref,5.,1.)*fade(dist[y,x],6.,4.7)
    strength*=(clustered<=2)&(around.min(axis=0)>ref-22.)
    out[y,x]=center-strength*(excess-1.)*.87
    return int(np.sum(center-out[y,x]>.5))


def restore_band(raw, initial, win, mask, sides, normals, params, opacity, report):
    """仅在 5.5 已有柔边范围内写入。先恢复内部，再用内外可靠样本插值。"""
    dist = np.minimum.reduce(sides)
    transmission = 1.-opacity
    out = initial.copy()
    # 对明显没受色块影响的浅色前景，保留原图。
    foreground = (dist > .7) & (raw > 255.*transmission+26.)
    out[foreground] = raw[foreground]
    nearest = np.argmin(sides,axis=0)
    y,x = np.nonzero((win > 0) & (dist < 3.85) & ~foreground)
    if not len(y):
        return out
    side = nearest[y,x]
    span = np.where(side%2==0,sides[0][0,0]+sides[2][0,0],sides[1][0,0]+sides[3][0,0])
    d = dist[y,x]
    offset = np.array(params)[side,0]
    z = d-offset
    nx,ny = np.asarray(normals)[side].T
    along = np.minimum.reduce([np.where((side-k)%2==1,s[y,x],np.inf) for k,s in enumerate(sides)])
    # 角部的内部参考向两条边的内侧同时移动，避免取到另一条边的残影。
    tangent = np.where(side%2==0,sides[3][y,x],sides[0][y,x])
    other = np.where(side%2==0,sides[1][y,x],sides[2][y,x])
    tx,ty = np.asarray(normals)[np.where(side%2==0,3,0)].T
    move = np.clip(3.3-tangent,0.,5.)-np.clip(3.3-other,0.,5.)
    def read(data, at, k=0., inside=False):
        shift = at-z
        tangent_shift = k+move if inside else k
        return sample(data,x+shift*nx+tangent_shift*tx,y+shift*ny+tangent_shift*ty)

    outer_samples = np.stack([read(raw,-t,k) for t in (3.15,4.3,5.45) for k in (-1.,0.,1.)])
    depths = np.minimum(span*.50,5.2)
    inner_samples = np.stack([read(raw,depths+dt,k,True) for dt in (-1.,0.,1.) for k in (-1.,0.,1.)])
    paper = np.median(outer_samples,axis=0)
    dark = np.median(inner_samples,axis=0)
    mad_out = np.median(abs(outer_samples-paper),axis=0)
    mad_in = np.median(abs(inner_samples-dark),axis=0)
    interior = np.median(np.stack([read(out,depths+dt,k,True) for dt in (-1.,0.,1.) for k in (-1.,0.,1.)]),axis=0)
    g = raw[y,x]
    good = ((paper > 145.) & (abs(dark-paper*transmission)<14.) & (mad_out < 6.) &
            (mad_in < 6.) & (along > 3.) & (span > 6.))
    coverage = empirical_profile(z,g,paper,dark,good,mask[y,x])
    # 反算后的内侧和未覆盖的外侧是插值的两个端点。平滑限制过强的梯度。
    blend = np.clip((z+3.8)/(depths+3.8),0.,1.)
    target = paper + blend*np.clip(interior-paper,-32.,32.)
    err = g - (paper + coverage*(dark-paper))
    # 允许真实的抗锯齿过渡偏离模型，避免把强笔画当成一条要抹掉的暗边。
    trust = (fade(paper,95,146)*fade(span,4.,7.)*fade(mad_out,21.,5.)*
             fade(mad_in,14.,4.)*fade(abs(dark-paper*transmission),29.,12.))
    trust *= fade(abs(err),55.,18.)
    # 线条从外侧延续到里面时，根据两端真实信号保留笔画。
    outside_line = np.minimum(read(raw,-3.1),read(raw,-4.35))
    inside_line = np.minimum(read(raw,depths,0.,True),read(raw,depths-.85,0.,True))
    ink = np.minimum(paper-outside_line,(dark-inside_line)/max(.1,transmission))
    trust *= 1.-fade(ink,13.,48.)
    # 高亮前景、原有高光和确定未被遮住的线条不参与去边。
    trust *= 1.-fade(g-paper,33.,62.)
    trust *= 1.-fade(paper-g,35.,80.)*fade(-z,.35,.90)
    trust *= fade(z,-1.87,-1.47)*fade(z,3.85,2.45)
    # 深色笔画附近缺少平坦基准，不能用相邻白底覆盖可见线稿。
    trust *= 1.-fade(dark*.52-g,1.,13.)*fade(z,-.3,.5)
    trust *= fade(g,8.,22.)
    # 外侧噪点只纠正能观测到的过亮部分，避免扩大暗轮廓。
    outside = z < -.84
    target = np.where(outside,np.minimum(g,target),target)
    fixed = out[y,x]
    fixed = np.where(z < -.75,np.minimum(g,fixed),fixed)
    # 若短边落在原画轮廓外，框缘仍然是亮色前景，拒绝对它再次提亮。
    # 浅色小框内透出的纸白本身就可能高于 130。保留超出透光上限的亮前景。
    threshold = max(130., 255.*transmission+12.) if report.get('small_tone') else 130.
    untinted = (g>133.) & ((read(raw,1.45) > threshold) | (g > 255.*(1.-opacity*mask[y,x])+21.))
    fixed = np.where(untinted | (g<=7.), g, fixed)
    out[y,x] = fixed+trust*(target-fixed)
    if 'original_opacity' in report:
        # 极窄且主要由笔画组成的区域，用同方向相邻样本抑制断点。
        inner_band = (d > -.75) & (d < 2.3)
        anchor = np.minimum(paper,read(raw,-2.1))
        line = (g <= 255.*transmission+14.) & (g > 6)
        base = np.where(line, np.minimum(g/transmission,255.), g)
        soft = np.where(line,base,np.minimum(anchor, np.maximum(g,initial[y,x])))
        out[y,x] = np.where(inner_band,.78*soft+.22*out[y,x],out[y,x])
        inside = (win > .02) & ~foreground
        avg = out.copy()
        weight = np.ones_like(raw)
        for j,i in ((-1,0),(1,0),(0,1),(0,-1),(-1,-1),(1,1),(-1,1),(1,-1)):
            b = np.roll(out,(j,i),axis=(0,1))
            w = np.roll(inside,(j,i),axis=(0,1))*(.42 if j*i else .92)/(1.+((b-out)/87.)**2)
            avg += w*b
            weight += w
        out = np.where(inside,avg/weight,out)
    else:
        report['isolated_points']=quiet_points(out,dist,foreground)
    out[foreground] = raw[foreground]
    report.update(edge_pixels=int(np.count_nonzero(np.abs(out[y,x]-fixed)>=.5)),
                  protected_pixels=int(foreground.sum()), profile_samples=int(good.sum()))
    return out
