"""分区修复后的窄边净化。所有判断在修改前的同一份图上完成。"""
from ui_locale import tr
import cv2
import numpy as np

DEFAULT = 80

def level(value):
    if isinstance(value,bool) or int(value)!=float(value) or not 0<=int(value)<=100:
        raise ValueError(tr('边缘净化强度应为 0 到 100 的整数。'))
    return int(value)

def clean(fixed, raw, profile, sides, normals, allowed, amount):
    """只收敛到邻域底色，保留深色墨迹、纹理和自然明暗过渡。"""
    trans,mask,dist,count,confidence,_=profile
    if amount<=0 or trans<.115 or count<8 or confidence<.25:
        return fixed
    # 只看实测的透明度过渡带。受保护的亮前景、框外和未修复的点不参与。
    use=allowed & (dist>=-1.25) & (dist<=2.25) & (mask>.035)
    use &= (fixed>165.) & (fixed<249.) & (fixed>raw+2.)
    use &= ~((dist>.90)&(raw>255.*trans+14.))
    use[:3]=use[-3:]=False
    use[:,:3]=use[:,-3:]=False
    yy,xx=np.nonzero(use)
    if not len(yy):return fixed
    grid=np.arange(-3,4,dtype='f')
    dy,dx=np.meshgrid(grid,grid,indexing='ij')
    dx,dy=dx.ravel(),dy.ravel()
    # 局部成群的小墨点优先视为网点。只数独立墨点，避免长轮廓占满纹理计数。
    ink=(cv2.blur(fixed,(7,7))-fixed>31.).astype('uint8')
    n,_,stats,centres=cv2.connectedComponentsWithStats(ink,connectivity=8)
    small=(stats[1:,cv2.CC_STAT_AREA]<=22)&(stats[1:,cv2.CC_STAT_WIDTH]<=6)&(stats[1:,cv2.CC_STAT_HEIGHT]<=6)
    dots=np.zeros_like(ink)
    coords=np.rint(centres[1:][small]).astype(int)
    dots[coords[:,1],coords[:,0]]=1
    density=cv2.boxFilter(dots,cv2.CV_16U,(19,19),normalize=False,borderType=cv2.BORDER_CONSTANT)
    # 用原图再核对线稿。旧修复偶尔已经把墨线提浅，此时不能只靠修复图判断。
    inverse=(raw/np.maximum(.05,1.-(1.-trans)*mask)).astype('f')
    ink_min=cv2.erode(inverse,np.ones((3,3),'uint8'))
    windows=np.lib.stride_tricks.sliding_window_view(fixed,(7,7))
    result=fixed.copy()
    for start in range(0,len(xx),2048):
        y,x=yy[start:start+2048],xx[start:start+2048]
        if sides is None:
            nx,ny=normals[0][y,x],normals[1][y,x]
        else:
            which=np.argmin([s[y,x] for s in sides],axis=0)
            nx,ny=np.asarray(normals,dtype='f')[which].T
        # 在原像素格上沿法线取样，避免插值把细线掺入估计。
        normal=nx[:,None]*dx+ny[:,None]*dy
        across=np.abs(ny[:,None]*dx-nx[:,None]*dy)
        samples=windows[y-3,x-3].reshape(len(y),49)
        strip=(across<=1.55)&(abs(normal)<=2.65)
        def flank(offset):
            take=strip & (offset>=.82)
            size=take.sum(axis=1)
            values=np.sort(np.where(take,samples,300.),axis=1)
            rows=np.arange(len(y))
            return (values[rows,size//2]+values[rows,(size-1)//2])*.5,values[:,1]
        outer,lo=flank(-normal)
        inner,li=flank(normal)
        tone=(outer+inner)*.5
        gap=tone-fixed[y,x]
        # 跨过边界的笔画和大跨度色阶优先保留。网点、排线会在邻带重复出现。
        quiet=(tone>181.) & (density[y,x]<5) & (fixed[y,x]>tone*.76) & (abs(outer-inner)<19.) & (np.minimum(lo,li)>tone-30.)
        quiet &= (inverse[y,x]>.755*tone)&(ink_min[y,x]>.69*tone)
        quiet &= ((samples<tone[:,None]-42.).sum(axis=1)<=7)
        quiet &= (gap>5.) & (gap<68.) & (raw[y,x]>=trans*(tone-52.)-3.)
        # 沿笔画方向有较暗的相邻支撑时，不拉亮线尖和交叉处。
        dark=samples<(tone-np.maximum(13.,.53*gap))[:,None]
        cross=dark & (abs(normal)>.66) & (abs(normal)<1.8) & (across<1.44)
        quiet &= ~cross.any(axis=1)
        # 重复平行细线或斜纹即使没有明显的孤立墨点也有显著的局部灰度起伏。
        mid=np.median(samples,axis=1)
        quiet &= np.median(abs(samples-mid[:,None]),axis=1)<8.
        # 邻带估计与小窗口中位数取更保守者，留下一点局部灰阶起伏。
        target=np.minimum(tone,np.median(samples.reshape(-1,7,7)[:,1:6,1:6],axis=(1,2))+2.)
        correction=np.clip(target-fixed[y,x]-2.,0.,52.)*quiet
        result[y,x]+=correction*(amount/100.)
    return result

