"""独立细线检查。抗锯齿曲线的方向、宽度、灰度和网格方向均独立随机。"""
from concurrent.futures import ProcessPoolExecutor
import cv2
from PIL import Image
import numpy as np
from test_smart import api, solve, repair, wave


def trial(seed):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    pitch = u(3.24,3.75)
    card = wave(pitch, int(rng.integers(0,8)), tilt=u(-13.,13.))
    y,x = np.indices(card.shape)
    t = u(-np.pi,np.pi)
    v,w = (x-96)*np.cos(t)+(y-72)*np.sin(t), (y-72)*np.cos(t)-(x-96)*np.sin(t)
    cov = np.clip(u(.4,2.4)+.5-abs(w-v*v*u(-.008,.008)),0,1)
    pen = u(0,45) + u(-.06,.06)*v
    truth = np.rint(card*(1-cov)+np.maximum(0.,pen)*cov)
    r = api.Region(96,72,122.,44.,u(-72,72))
    d = np.minimum.reduce(repair.geometry(card.shape,r.rect())[0])
    mask = repair.cdf(np.clip(d/u(.42,.72),-6,6))
    raw = np.rint(truth*(1.-mask*u(.38,.72))).astype('uint8')
    if seed%3:
        quality = int(rng.integers(68,95))
        buf = cv2.imencode('.webp',raw,[cv2.IMWRITE_WEBP_QUALITY,quality])[1]
        raw = cv2.imdecode(buf,cv2.IMREAD_GRAYSCALE)
    im = Image.fromarray(raw)
    body = (d>0)&(cov>=.88)
    boundary = (d>0)&(cov>.04)&(cov<.88)
    result = []
    for mode in ['screen','adaptive','smart']:
        out,info=solve(im,r,mode)
        err=abs(out-truth)
        result += [err[body].mean() if body.any() else np.nan, err[boundary].mean()]
    return result


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=np.array(list(pool.map(trial,range(51000,51120),chunksize=3)))
    for name,rows in [('all',data),('uncompressed',data[::3]),('WebP',data[np.arange(len(data))%3!=0])]:
        print(name,len(rows),'body/AA MAE 5.5, 2.1, 2.2',np.nanmean(rows,axis=0).round(4),
              'valid',np.isfinite(rows[:,:2]).sum(0),'wins vs 5.5',(rows[:,4:6]<rows[:,:2]).sum(0),flush=True)
