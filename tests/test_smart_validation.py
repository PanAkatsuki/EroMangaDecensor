"""额外回归。用独立临时库验证优先级，用合成几何图单独统计细线像素。"""
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import bookstore, repair, surfaces
from clean_batch import digest
from test_smart import solve, workload, bench
from test_texture import pattern
from PIL import Image


def storage():
    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, LOCALAPPDATA=root):
        os.environ.pop('MANGADECENSOR_PREFS_DIR',None)
        base=Path(root)/'Decensor175'
        old=bookstore.Catalog(base/'library.sqlite3')
        old.create(root,'old',settings={'surface':'screen'})
        prev=bookstore.Catalog(base/'2.1-Test'/'library.sqlite3')
        prev.create(root,'prev',settings={'surface':'adaptive'})
        hashes=(digest(old.path),digest(prev.path))
        current=bookstore.Catalog()
        assert current.path==Path(root)/'EroMangaDecensor'/'library-v2.sqlite3'
        assert not current.path.with_name('library.sqlite3').exists()
        assert current.latest(root)['settings']['surface']=='adaptive'
        current.create(root,'smart',settings={'surface':'smart'})
        assert bookstore.Catalog().latest(root)['settings']['surface']=='smart'
        assert hashes==(digest(old.path),digest(prev.path))
        print('2.1 snapshot takes precedence, old DBs unchanged',flush=True)


def line(index):
    ref,im,d,r=workload(index)
    y,x=np.indices(d.shape)
    ink=(abs(y-(.19*x+68+.0009*(x-110)**2))<1.35) & (d>0)
    assert ink.any()
    return [np.mean(abs(solve(im,r,s)[0][ink]-ref[ink])) for s in ('screen','adaptive','smart')]


def other(i):
    ref,raw,d,r,kind=pattern(i)
    out,n=solve(Image.fromarray(raw),r,'smart')
    # 历史 smart 回退应与直接选择平涂一致。
    base,_=repair.restore(Image.fromarray(raw),[r],block_type='uniform',surface='flat')
    base=np.asarray(base.convert('L'),float)
    if n['screen_route']=='flat':
        assert np.array_equal(out,base)
    return [n['screen_route']=='flat',np.mean(abs(out[d>0].astype(float)-ref[d>0])),
            np.mean(abs(base[d>0].astype(float)-ref[d>0]))]


if __name__=='__main__':
    storage()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for pitch in (2.976,3.443,3.472):
            rows=np.array(list(pool.map(line,[(pitch,i) for i in range(801,848,2)],chunksize=3)))
            print(pitch,'stroke pixels',len(rows),'MAE 5.5 / 2.1 / 2.2',rows.mean(0).round(4),flush=True)
        for kind in (0,2,3,4):
            rows=np.array(list(pool.map(other,[i for i in range(31200,31500) if (i//3)%5==kind],chunksize=4)))
            print('controls',kind,'flat route',int(rows[:,0].sum()),'of',len(rows),'MAE smart / flat',rows[:,1:].mean(0).round(4),flush=True)
    bench(800,48,30900)
