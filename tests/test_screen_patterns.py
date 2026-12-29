"""对有角度、压缩和选框偏移的几何样本做整条路径评估。命令行可传起始编号和数量。"""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from PIL import Image
from test_texture import pattern
from test_adaptive_screen import solve, grid, wave


def evaluate(index):
    ref, raw, dist, r, kind = pattern(index)
    im = Image.fromarray(raw)
    rows = []
    for mode in ('screen', 'adaptive', 'flat'):
        out, info = solve(im, r, mode)
        error = abs(out-ref)
        rows.append([error[dist>3].mean(), error[abs(dist)<2].mean(),
                     int(info['surface_used']=='adaptive'), int(info.get('screen_filtered_pixels',0)>0)])
    return kind, rows


def run(start=30300, n=300):
    errors = []
    for t in range(0,91,3):
        fit = grid.detect(wave(4.72,tilt=t))
        assert fit is not None
        errors.append(abs(fit.period-4.72))
    print('rotation sweep',len(errors), 'maximum error', round(max(errors),6),flush=True)
    assert max(errors)<.002
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = list(pool.map(evaluate, range(start,start+n),chunksize=4))
    print('start',start,'count',n,'MAE (core/rim) per image, equal weights')
    for idx,name in enumerate(('lines','dots','hatch','flat','rim')):
        a = np.array([row for kind,row in data if kind==idx])
        if len(a)==0:
            continue
        print(name,len(a),'detected',int(a[:,1,2].sum()),'filtered',int(a[:,1,3].sum()),
              'lower core error than 5.5',int((a[:,1,0]<a[:,0,0]).sum()))
        for key,avg in zip(('screen','adaptive','flat'),a.mean(axis=0)):
            print(key,*avg[:2].round(4))
        assert np.isfinite(a).all()


if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
