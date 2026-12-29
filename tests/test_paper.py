"""只读网纹基准。仅取亮度和方差高度均匀的周期性纸纹，所有中间数据只在内存中使用。"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from PIL import Image
import cv2
import adaptive_screen as grid
import engine55
from test_smart import api, solve, metrics
cv2.setNumThreads(1)


def paper_sample(src):
    # 用不重叠的 72×72 窗口选均匀纸纹。排除纯色、渐变、墨线、文字和任何明显结构。
    z = src.astype('f')
    low = cv2.GaussianBlur(z,(0,0),2.2)
    size = 72
    h,w = (k//size for k in z.shape)
    if not h or not w:
        return
    def blocks(v):
        return v[:h*size,:w*size].reshape(h,size,w,size).transpose(0,2,1,3)
    dc = blocks(low)
    tone = dc.mean((2,3))
    sigma = blocks(z).std((2,3))
    eligible = (tone>106)&(tone<230)&(sigma>10)&(sigma<80)
    eligible &= (np.ptp(dc,axis=(2,3))<11.)&(dc.std((2,3))<1.7)
    hp=z-cv2.GaussianBlur(z,(0,0),1.25)
    candidates=[]
    for i,j in np.argwhere(eligible):
        tile=blocks(z)[i,j]
        amp = tile.reshape(6,12,6,12).std(axis=(1,3))
        if amp.std()>.115*amp.mean() or amp.min()<.68*amp.mean():
            continue
        v=grid._vote(blocks(hp)[i,j,12:60,12:60])
        if v is None or v[1]<.018:
            continue
        p=np.sqrt(2.)/np.linalg.norm(v[0],axis=1).mean()
        candidates.append((v[1],float(p),tile.copy()))
    if candidates:
        _,period,tile=max(candidates,key=lambda row:row[0])
        return period,tile


def replace_box(r,rng):
    from dataclasses import replace
    return replace(r,x=r.x+rng.normal(0,.23), y=r.y+rng.normal(0,.23),
                 w=r.w+rng.uniform(-.45,.45),h=r.h+rng.uniform(-.45,.45))


def trial(pitch,ref,seed,stress=False):
    rng=np.random.default_rng(seed)
    alpha=rng.uniform(.40,.68)
    r=api.Region(36,36,49.,20.,rng.uniform(-44,44))
    d=np.minimum.reduce(engine55.geometry(ref.shape,r.rect())[0])
    mask=engine55.cdf(np.clip(d/rng.uniform(.40,.68),-6,6))
    roi=replace_box(r,rng)
    gray=ref.astype(float)
    if stress:
        # 增强网点局部振幅，再让遮罩边缘有轻微额外衰减。参考保留原始网点。
        low=cv2.GaussianBlur(gray,(0,0),max(1.9,.65*pitch))
        gray+=rng.uniform(.12,.52)*(gray-low)*mask
        mask=mask+rng.uniform(.022,.074)*np.exp(-.5*((d-rng.uniform(.42,1.12))/rng.uniform(.40,.83))**2)
    raw=np.rint(np.clip(gray*(1.-alpha*mask),0.,255.)).astype('uint8')
    im=Image.fromarray(raw)
    a,_=solve(im,roi,'adaptive25')
    b,j=solve(im,roi,'adaptive26')
    return [pitch,seed,*metrics(a,ref,d),*metrics(b,ref,d),j.get('inverse_sides',0),j.get('inverse_pixels',0)]


def run(pair):
    idx,path,seed=pair
    with Image.open(path) as im:t=paper_sample(np.asarray(im.convert('L')))
    if not t:return None
    return [[trial(*t,seed+idx+200*n,stress) for n in range(6)] for stress in (False,True)]


def stats(group,data):
    if len(data):
        print(group,len(data),data[:,2:].mean(0).round(4).tolist(), 'lower', (data[:,4:6]<data[:,2:4]).sum(0),'higher',(data[:,4:6]>data[:,2:4]).sum(0),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--seed',type=int,default=323000)
    args=parser.parse_args()
    print('MAE 2.5 inner, rim / 2.6 inner, rim / sides, pixels / lower, higher counts per zone')
    with ProcessPoolExecutor(max_workers=3) as pool:
        for n,path in enumerate(args.folders):
            tasks=((i,p,args.seed) for i,p in enumerate(sorted(path.glob('*.webp'))))
            data=np.array([v for v in pool.map(run,tasks,chunksize=3) if v is not None])
            if not data.size:
                print('No eligible sample',flush=True)
                continue
            for i,key in enumerate(('control','stress')):
                a=data[:,i].reshape(-1,data.shape[-1])
                stats(f'group {n+1} {key}',a)
                print('tiles',len(data),'max MAE increase',np.maximum(0.,(a[:,4:6]-a[:,2:4]).max(0)).round(4),flush=True)
