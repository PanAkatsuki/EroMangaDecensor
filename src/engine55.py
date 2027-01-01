"""Clean 3.0 Beta 4. Pixel inversion and adaptive halftone filtering, based on Clean 2.0."""
from ui_locale import tr
import numpy as np
from PIL import Image
from restoration.sampling import (
    SIGMA, OFFSETS, unit, mean,
    std, cdf, geometry, side_info,
    exposure, refine_edges, seam_correction, screen_period,
    opacity_prior, local_patch,
)
from restoration.integer_screen import (
    noise_scale, phase_filter, match_dots, dense_screen,
    local_continuity, shade_samples, balance_shading, finish_shading,
    residual_strip, refine_shading,
)
from restoration.sampling import invert
from restoration.integer_screen import filter_integer


def solve(raw,bar,prior,manual,step,fine=True,report=None,*,edge_params=None):
    sides,normals,window=geometry(raw.shape,bar)
    dist=np.minimum.reduce(sides)
    alpha,slope=exposure(raw,sides,normals,window,prior)
    if manual is not None:
        alpha,slope=manual,0.
    if alpha==0:
        return raw.copy(),window,0.
    mask,params=refine_edges(raw,sides,normals,window,alpha)
    if edge_params is not None:
        edge_params.extend(params)
    inv=invert(raw,sides,normals,mask,alpha,slope)
    if step:
        clean=filter_integer(inv,sides,normals,dist,mask,step,alpha,manual,fine,report)
    else:
        # 无可靠网点时保留反算细节，不强行套用某个周期。
        clean=inv
    return np.where(window>0,clean.clip(0,255),raw),window,float(alpha)


from restoration.sampling import oversize as _oversize


def restore(image,regions):
    """每次从未修改过的源像素计算。重合区域取覆盖更完整的框，避免重复提亮。"""
    src=np.asarray(image.convert('RGB'))
    gray=np.asarray(image.convert('L'))
    result=src.copy()
    weights=np.zeros(gray.shape,np.float32)
    measurements=[]
    for r in regions:
        bar=r.rect()
        extent=r.extent()
        if np.prod(extent*2+66)>1200000:
            measurements.append((r.estimate if r.estimate is not None else .48,0,-1))
            continue
        data,local,_,_=local_patch(gray,bar)
        sides,normals,_=geometry(data.shape,local)
        seed,n=opacity_prior(data,sides,normals,r.estimate)
        step=screen_period(data)
        measurements.append((seed,n,step))
    # 同页色块的估计值非常接近时才共享先验，以减轻小样本的偏差。
    out=[]
    for r,(seed,n,step) in zip(regions,measurements):
        near=[(a,k) for a,k,_ in measurements if k>15 and abs(a-seed)<.032]
        if near:
            ordered=sorted(near)
            mass=np.cumsum([min(k,600)**2 for a,k in ordered])
            a0=ordered[int(np.searchsorted(mass,mass[-1]/2.))][0]
            seed=a0+(seed-a0)*min(.25,(n/850.)**2)
        report={'fine_pixels':0}
        if step<0:
            used=r.override if r.override is not None else seed
            _oversize(src,gray,result,weights,r,used)
        else:
            raw,bar,region,keep=local_patch(gray,r.rect())
            fixed,win,used=solve(raw,bar,seed,r.override,step,getattr(r,'fine',True),report)
            coverage=win[keep]
            take=coverage>weights[region]
            delta=np.rint(fixed[keep][take])-raw[keep][take]
            result[region][take]=np.clip(src[region][take]+delta[:,None],0,255).astype(np.uint8)
            weights[region][take]=coverage[take]
        out.append({**report,'opacity_used':round(float(used),6),'period_px':int(max(0,step)),
                    'algorithm':'simple' if step<0 else ('halftone' if step else 'tone')})
    return Image.fromarray(result),out
