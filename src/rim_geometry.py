"""分段透过率和同相位修正共用的真实轮廓坐标。只做几何计算。"""
from dataclasses import dataclass
import numpy as np
import polyshape as poly

def _strips(q, shape, radius):
    """沿长轴扫描有限线段。坐标取像素中心，凹口和拐角按最近边归属。"""
    height, width = shape
    records = []
    winding = 1 if sum(a*d-b*c for (a,b),(c,d) in poly.edges(q))>0 else -1
    pad = int(np.ceil(1.42*radius))+1
    for side, ((a,b),(c,d)) in enumerate(poly.edges(q)):
        dx, dy = c-a, d-b
        length = np.hypot(dx,dy)
        if length<1.e-6:
            continue
        vertical = abs(dy)>abs(dx)
        u,v,du,dv,stop = (b,a,dy,dx,height) if vertical else (a,b,dx,dy,width)
        lo = max(0,int(np.floor(min(u,u+du)-radius)))
        hi = min(stop,int(np.ceil(max(u,u+du)+radius)))
        if hi<=lo:
            continue
        i = np.arange(lo,hi)
        j = np.floor(v+(i+.5-u)*(dv/du)).astype(int)[:,None]+np.arange(-pad,pad+1)
        i = np.broadcast_to(i[:,None],j.shape)
        x,y = (j,i) if vertical else (i,j)
        t = ((x+.5-a)*dx+(y+.5-b)*dy)/length
        z = winding*((y+.5-b)*dx-(x+.5-a)*dy)/length
        end = np.minimum(t,length-t)
        dist2 = z*z+np.minimum(end,0.)**2
        use = (x>=0)&(x<width)&(y>=0)&(y<height)&(dist2<=radius**2)
        if use.any():
            records.append((y[use]*width+x[use],dist2[use],np.full(use.sum(),side),
                            t[use],z[use],end[use]))
    if not records:
        return (np.empty(0,int),)*5
    pixel,dist,side,t,z,end = (np.concatenate(col) for col in zip(*records))
    order = np.lexsort((dist,pixel))
    # 两条边距离相同的中线和顶点附近不作参考。
    ids = order[np.r_[True,np.diff(pixel[order])!=0]]
    ids = ids[end[ids]>1.25]
    ids = ids[np.lexsort((t[ids],side[ids]))]
    return pixel[ids],side[ids],t[ids],z[ids],end[ids]



@dataclass
class Side:
    index: int
    length: float
    normal: tuple
    y: np.ndarray
    x: np.ndarray
    t: np.ndarray
    d: np.ndarray
    end: np.ndarray

    def targets(self,active):
        return (self.d> -1.45)&(self.d<3.)&active[self.y,self.x]


class Contour:
    def __init__(self,shape,keep,bar,grid,polygon=None,depth=None):
        self.valid = np.zeros(shape,bool)
        self.valid[keep] = True
        self.depth = depth
        # Only the current patch owns this mask. Never serialize it into
        # a batch report or share it across neighboring polygon tiles.
        self.border_fixed = None
        self.responses = None
        self.optics = None
        if polygon is None:
            x,y,angle,w,h = bar
            c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
            q = tuple((x+i*c-j*s,y+i*s+j*c) for i,j in ((0,0),(w,0),(w,h),(0,h)))
        else:
            q = tuple(polygon)
            if sum(a*d-b*c for (a,b),(c,d) in poly.edges(q))<0:
                q = q[::-1]
        self.count = len(q)
        # The normal strips omit tips. Keep the actual vertices for the
        # Flat junction pass without changing any existing sampling masks.
        self.vertices = q
        radius = np.clip(1.65*grid.period,5.8,9.) if grid is not None else 5.8
        pixel,side,t,z,end = _strips(q,shape,radius)
        y,x = np.divmod(pixel,shape[1])
        valid = self.valid[y,x]
        if depth is not None:
            # 只取确实落在该线段法线上的样本，避免跨越狭窄的凹口。
            valid &= abs(depth[y,x]-z)<.02
        self.sides = []
        for k,((a,b),(c,d)) in enumerate(poly.edges(q)):
            lo,hi = np.searchsorted(side,[k,k+1])
            if hi<=lo:
                continue
            i = np.flatnonzero(valid[lo:hi])+lo
            if not len(i):
                continue
            length = np.hypot(c-a,d-b)
            normal = ((b-d)/length,(c-a)/length)
            self.sides.append(Side(k,length,normal,y[i],x[i],t[i],z[i],end[i]))
