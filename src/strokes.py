"""按区域估计半透明叠层和压缩造成的局部线稿误差。网络仅使用 7×7 的邻域和不透明度。"""
from pathlib import Path
from functools import lru_cache
import numpy as np

WIDTH=7
HALF=WIDTH//2


def descriptors(raw,base,d,coverage,opacity):
    ideal=raw/np.maximum(.09,1.-opacity*coverage)
    # 提供反算前后的差异和有符号距离，保留亮边未截断的信号。
    return np.stack(((base-180.)/75., np.clip((ideal-base)/32.,-4.,4.),
                     np.clip(d/2.,-1.,1.)),axis=-1).astype(np.float32)


def patches(desc,y,x,alpha):
    # 调用方保证局部裁片有 3px 以上的边距。
    windows=np.lib.stride_tricks.sliding_window_view(desc,(WIDTH,WIDTH),axis=(0,1))
    selected=windows[y-HALF,x-HALF].reshape(len(y),-1)
    extra=np.empty((len(y),4),np.float32)
    extra[:,0:3]=desc[y,x]
    extra[:,3]=(alpha-.68)*5.
    return np.concatenate((selected,extra),axis=1)


@lru_cache(maxsize=1)
def weights():
    with np.load(Path(__file__).with_name('strokes.npz'),allow_pickle=False) as data:
        return tuple((data[f'w{j}'],data[f'b{j}']) for j in range(len(data.files)//2))


def predict(features):
    layers=weights()
    for w,b in layers[:-1]:
        z=features@w+b
        features=np.maximum(z,.08*z)
    w,b=layers[-1]
    return ((features@w+b)*32.).ravel()



@lru_cache(maxsize=1)
def permutations():
    a=np.arange(147).reshape(3,WIDTH,WIDTH)
    return tuple(np.r_[np.rot90(a[:,:,::flip],rot,(1,2)).ravel(),147:151]
                 for flip in (1,-1) for rot in range(4))


def adjust(raw,base,d,win,alpha,report,sides,normals,level=100):
    from blend import mean
    from split_tone import fade
    if not .43<alpha<.87:return base
    ceiling=255.*(1.-alpha)
    protected=(d>1.65)&(raw>ceiling+22.)
    protected|=(d>.7)&(raw>ceiling+26.)&(abs(base-raw)<.01)
    var=np.maximum(0.,mean(base*base)-mean(base)**2)
    strength=fade(np.sqrt(var),2.,12.)*fade(d,-2.8,-1.2)
    strength*=fade(alpha,.43,.54)*fade(alpha,.87,.82)
    strength[:HALF]=strength[-HALF:]=0.
    strength[:,:HALF]=strength[:,-HALF:]=0.
    y,x=np.nonzero((strength>.025)&~protected&(raw>3.))
    if not len(y):return base
    desc=descriptors(raw,base,d,win,alpha)
    output=base.copy()
    for j in range(0,len(x),4096):
        iy,ix=y[j:j+4096],x[j:j+4096]
        features=patches(desc,iy,ix,alpha)
        estimates=np.stack([predict(features[:,p].copy(order='C')) for p in permutations()])
        correction=estimates.mean(0)
        certainty=fade(estimates.std(0),28.,9.)
        amount=strength[iy,ix]*certainty
        if report.get('line_guided'):
            amount*=.72
            correction=np.clip(correction,-48.,65.)
        output[iy,ix]+=amount*np.clip(correction,-78.,80.)
    output=np.clip(output,0.,255.)
    from continuity import bridge
    if sides is not None:output=bridge(output,sides,normals,protected,report)
    # 小范围平涂底色的亮边清理。密集且连续的白色高光保留。
    ring=(d<-4.85)&(d>-12.)
    avg=mean(base)
    ref=ring&(avg>154.)&(mean(base**2)-avg**2<28.)
    if ref.sum()>.63*ring.sum() and ref.sum()>18:
        lo,paper,hi=np.percentile(avg[ref],[6,50,94])
        if hi-lo<4.8 and paper<248.:
            diff=output-paper
            sustained=fade(mean((diff>14.).astype(float)),.38,.82)*fade(mean((diff>12.).astype(float),2),.19,.5)
            pull=fade(diff,-8.,-.5)*(1.-sustained)*fade(d,-3.7,-1.65)
            output+=pull*(paper-output)
    # 限制在浅色低反差底灰上，避免沿细线的抗锯齿过渡被抹平。
    if 2.5<d.max()<13.:
        avg=mean(output)
        texture=np.sqrt(np.maximum(0.,mean(output**2)-avg**2))
        quiet=fade(texture,11.,4.)*fade(avg,156.,203.)*fade(d,-1.9,.5)
        uniform=fade(abs(avg-mean(output,2)),8.,3.)
        output+=.77*quiet*uniform*(avg-output)
    output=np.where(protected,base,output)
    output=base+(output-base)*(level/100.)
    report['stroke_pixels']=int((abs(output-base)>.5).sum())
    return output
