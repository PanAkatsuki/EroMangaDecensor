"""初始反算的窄带坐标。只沿实际边取样，计算块和黄色外框不产生新的边。"""
from dataclasses import dataclass
import numpy as np
import polyshape as poly


@dataclass
class Band:
    # pos 索引原图块或拼接后的一维测光数组。x、y 始终为实像素坐标。
    pos: tuple
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    d: np.ndarray
    length: float
    taper: float | np.ndarray = 1.
    fitted: bool = True


def rectangle(sides, bar, offsets, keep, grid):
    """复用亚像素拟合的矩形坐标，保留 v1.18 的取样顺序及边端保护。"""
    w,h=bar[3:]
    inside=None
    if keep is not None:
        inside=np.zeros_like(sides[0],dtype=bool)
        inside[keep]=True
    for (side,along,length,width),fit in zip((
            (sides[0],sides[3],w,h),(sides[1],sides[0],h,w),
            (sides[2],sides[1],w,h),(sides[3],sides[2],h,w)),offsets):
        if width<12. or length<max(31.,8.*grid.period):
            continue
        shift=fit[0]
        valid=(side>=shift-6.2)&(side<shift+6.2)&(along>=4.)&(along<length-4.)
        if inside is not None:
            valid &= inside
        y,x=np.nonzero(valid)
        if not len(x):
            continue
        order=np.argsort(along[y,x])
        y,x=y[order],x[order]
        yield Band((y,x),x,y,along[y,x],side[y,x]-shift,length)


def clear_runs(q, index):
    """在沿边坐标中裁剪其它线段。内侧需留 12 px，外侧需留 6.2 px。
    只排除有遮挡的区间。窄凹口不会把两个本来分开的采样窗连起来。
    """
    origin=np.array(q[index])
    vector=q[(index+1)%len(q)]-origin
    length=np.linalg.norm(vector)
    u,v=vector/length
    points=(np.asarray(q)-origin)@np.array(((u,-v),(v,u)))
    blocked=[]
    for j,((x,y),(xx,yy)) in enumerate(poly.edges(tuple(points))):
        if j==index:
            continue
        if max(y,yy)<=-6.2+1.e-7 or min(y,yy)>=12.-1.e-7:
            continue
        if abs(yy-y)>1.e-9:
            a,b=sorted(((-6.2-y)/(yy-y),(12.-y)/(yy-y)))
            x,xx=x+(xx-x)*max(a,0.),x+(xx-x)*min(b,1.)
        start,stop=sorted((x,xx))
        if stop>1.e-7 and start<length-1.e-7:
            blocked.append((start,stop))
    cursor=0.
    for start,stop in sorted(blocked):
        if start>cursor:
            yield cursor,start
        cursor=max(cursor,stop)
    if length>cursor:
        yield cursor,length


class Polygon:
    """收集每块非重叠区的原始透光率和参照。跨块的长边只拟合一次。
    保存量与边缘窄带有关，不需要为大选区保留整页的多份浮点图。
    """
    def __init__(self,q,alpha,grid):
        self.alpha=alpha
        self.grid=grid
        self.runs={}
        minimum=max(31.,8.*grid.period)
        for j,(a,b) in enumerate(poly.edges(q)):
            if np.hypot(a[0]-b[0],a[1]-b[1])<minimum:
                continue
            runs=[(i,k) for i,k in clear_runs(q,j) if k-i>=minimum]
            if runs:
                self.runs[j]=runs
        self.pieces={}

    def collect(self,contour,box,keep,raw,cov,reference,baseline,write):
        # 只收集一次。外框裁剪与覆盖权重仅决定能否写入，不参与估计。
        for side in contour.sides:
            if side.index not in self.runs:
                continue
            y,x=side.y,side.x
            ok=((y>=keep[0].start)&(y<keep[0].stop)&(x>=keep[1].start)&(x<keep[1].stop)
                &(side.d>=-6.2)&(side.d<6.2)&(side.end>=4.))
            if not ok.any():
                continue
            pos=(y[ok],x[ok])
            data=np.column_stack((pos[1]+box[1].start,pos[0]+box[0].start,
                                  side.t[ok],side.d[ok],raw[pos],cov[pos],
                                  reference[pos],baseline[pos],write[pos]))
            self.pieces.setdefault(side.index,[]).append(data)

    def packed(self):
        offset=0
        bands=[]
        parts=[]
        for j,pieces in sorted(self.pieces.items()):
            table=np.vstack(pieces)
            # 主排序为沿边位置，次排序保证相位拟合不依赖分块顺序。
            table=table[np.lexsort((table[:,0],table[:,1],table[:,2]))]
            for start,stop in self.runs[j]:
                lo,hi=np.searchsorted(table[:,2],(start+4.,stop-4.))
                if hi-lo<160:
                    continue
                part=table[lo:hi]
                parts.append(part)
                x,y,t,d=part[:,:4].T
                length=stop-start
                t=t-start
                # 靠近拐角时向未增强的结果平滑收敛，最近边归属保证不重复提亮。
                taper=np.clip((np.minimum(t,length-t)-4.)/3.,0.,1.)
                pos=(np.arange(offset,offset+len(x)),)
                bands.append(Band(pos,x.astype(int),y.astype(int),t,d,length,
                                  taper*taper*(3.-2.*taper),fitted=False))
                offset+=len(x)
        return bands,parts

    def finish(self,src,gray,result,report):
        import initial_edge
        bands,parts=self.packed()
        report['initial_edge_runs']=len(bands)
        if not bands:
            return
        x,y,_,_,raw,cov,reference,baseline,write=np.vstack(parts).T
        # 恢复原始测光域。候选透过率只由观测值和实际覆盖率计算。
        # 前面的网点与边缘处理保留独立参照，故可在收齐所有块后合并。
        prior=np.minimum(255.,raw/(1.-self.alpha*cov))
        corrected=initial_edge.calibrate(raw,cov,prior,bands,self.alpha,self.grid,report)
        if corrected is prior:
            return
        pos=np.nonzero(corrected!=prior)
        final=initial_edge.select(bands,(pos,prior[pos]),corrected,reference,baseline,report)
        take=(write>0)&(np.rint(final)!=np.rint(baseline))
        report['initial_edge_selected']=int(take.sum())
        if not take.any():
            return
        # 与 inner_tone._write 使用同一套原图亮度增量，不对已取整的成图叠加。
        ids=(y[take].astype(int),x[take].astype(int))
        delta=np.rint(final[take])-gray[ids]
        result[ids]=np.clip(src[ids]+delta[:,None],0.,255.).astype(np.uint8)
