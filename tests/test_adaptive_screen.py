"""仅用数值波形、几何线条和临时文件验证小数网点与防回归措施。"""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import io
import json
import os
import subprocess
import sys
import tempfile
import threading

import numpy as np
from PIL import Image
import adaptive_screen as grid
import annotations
import bookstore
import clean_beta as api
import clean_batch as cb
import engine55
import polyshape
import repair
import surfaces
from test_surface import bend


def wave(period, phase=0, shape=(144, 192), tilt=0):
    y, x = np.indices(shape, dtype=float)
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    u, v = x*c+y*s, y*c-x*s
    a, b = phase/8., (phase*5 % 8)/8.
    return np.rint(160. + 50.*np.cos(2*np.pi*((u % period)/period+a))
                   *np.cos(2*np.pi*((v % period)/period+b)))


def phase_benchmark(period, noise=0.):
    y, x = np.mgrid[:144, :192]
    dist = np.minimum(24.-np.abs(y-72), 72.-np.abs(x-96))
    mask = (dist >= 0).astype('d')
    keep = (dist > 12) & (x > 24) & (x < 168)
    rows = []
    for phase in range(8):
        truth = wave(period, phase)
        src = truth+noise*np.random.default_rng(521+phase).standard_normal(x.shape)*mask
        step = repair.screen_period(src)
        scale = engine55.noise_scale(src, dist, step)
        old = engine55.phase_filter(src, mask, scale, step)
        fit = grid.detect(src, dist)
        assert fit is not None and abs(fit.period-period) < .025
        out = grid.filter_tone(src, mask, fit)
        assert np.array_equal(src[mask == 0], out[mask == 0])
        def stats(data):
            return [100*data[keep].std()/truth[keep].std(),
                    np.mean(abs(data[keep]-truth[keep]))]
        rows.append([step, fit.period, scale, *stats(old), *stats(out), stats(src)[1]])
    return np.mean(rows, axis=0)


def fixture(period=3.44, phase=0, alpha=.56, noise=0., webp=None, stroke=False, tilt=0, angle=0):
    truth = wave(period, phase, (176, 216), tilt)
    y, x = np.indices(truth.shape)
    line = abs(y-.48*x-32) < .75
    if stroke:
        truth[line] = 18.
    r = api.Region(108, 88, 132, 56, angle, estimate=alpha, override=alpha)
    sides, _, mask = engine55.geometry(truth.shape, r.rect())
    dist = np.minimum.reduce(sides)
    raw = truth*(1-alpha*mask)
    raw += noise*np.random.default_rng(852+phase).standard_normal(x.shape)*mask
    im = Image.fromarray(np.rint(raw.clip(0,255)).astype('uint8')).convert('RGB')
    if webp is not None:
        buf = io.BytesIO()
        im.save(buf, format='WEBP', quality=webp)
        im = Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
    return im, r, truth, dist, line


def solve(im, r, mode='adaptive', kind='uniform'):
    out, info = repair.restore(im, [r], surface=mode, block_type=kind)
    return np.asarray(out.convert('L'), dtype=float), info[0]


def measure(period, **opts):
    im, r, truth, dist, line = fixture(period, **opts)
    stats = []
    for key in ('screen','adaptive','flat'):
        out, info = solve(im, r, key)
        if key=='adaptive':
            assert info['surface_used']=='adaptive' and abs(info['period_px']-period)<.04, info
        error = abs(out-truth)
        core = dist>6
        stats.append([error[core].mean(), error[abs(dist)<2].mean(), error[core & line].mean(),
                      100*out[core].std()/truth[core].std()])
    return np.array(stats)


def benchmark():
    print('period, noise, old step, fitted period, old scale, old contrast %, old MAE, new contrast %, new MAE, input MAE')
    for p in (3., 3.44, 4., 5.35, 7.25):
        for noise in (0., 8.):
            row = phase_benchmark(p, noise)
            print(p, noise, row.round(4).tolist())
            if noise:
                assert row[6] < .6*row[7]
            else:
                assert abs(row[5]-100.) < .01 and row[6] < .01
    print('full path, 8 phases, old / adaptive / flat, core MAE, rim MAE, line mask MAE, contrast %')
    for p in (3., 3.44, 4., 5.35):
        for kwargs in ({}, {'noise':3.5}, {'webp':80}, {'stroke':True,'noise':3.5}):
            scores = np.mean([measure(p, phase=i, **kwargs) for i in range(8)], axis=0)
            print(p, kwargs, scores.round(3).tolist())
            if p==3.44:
                assert scores[1,0] < scores[0,0]
    print('angle, opacity and long periods')
    for period, tilt, alpha, angle in [(2.45,0,.78,18), (3.44,9,.28,53), (6.1,-13,.65,90), (9.25,5,.72,-30)]:
        sample = measure(period, phase=2, tilt=tilt, alpha=alpha, angle=angle, noise=2.)
        print(period, tilt, alpha, angle, sample.round(3).tolist())
        assert sample[1,0] < sample[2,0]


def checks():
    assert surfaces.DEFAULT=='flat'
    im, r, truth, dist, line = fixture(noise=3., stroke=True, angle=14)
    assert grid.detect(np.zeros((10, 10))) is None
    y, x = np.indices(dist.shape)
    for data in [np.full_like(dist, 160), 160.+x*.3,
                 np.random.default_rng(7).normal(160, 25, dist.shape),
                 180+30*np.sin((x+y)*2*np.pi/3.44),
                 np.where(dist<-1.,truth,80.)]:
        assert grid.detect(data,dist) is None
    for kind in ('uniform', 'edge'):
        with patch.object(engine55,'phase_filter',side_effect=AssertionError('integer step')), \
             patch.object(repair,'phase_filter',side_effect=AssertionError('integer step')), \
             patch('restoration.sampling.screen_period',side_effect=AssertionError('legacy scan')):
            data, info = solve(im, r, kind=kind)
            assert info['surface_used']=='adaptive' and abs(info['period_px']-3.44)<.02
            assert info['screen_filtered_pixels']>0
            assert info['opacity_used']==r.override
            assert api.decode_marks({'image_size_wh':im.size,'detections':[r.json(1,info)]},im.size)==(r,)
            assert np.array_equal(solve(im, replace(r,override=0.), kind=kind)[0], im.convert('L'))
            poly = bend(r,3)
            changed, detail = solve(im,poly,kind=kind)
            assert detail['inner_polygon'] and detail['period_px']==info['period_px']
            cover = np.asarray(polyshape.mask(im.size,[poly]))>0
            assert np.array_equal(changed[~cover], np.asarray(im.convert('L'))[~cover])
            assert np.array_equal(data[dist>8],changed[dist>8])
            assert np.array_equal(data, solve(im,bend(r,0),kind=kind)[0])
            plain = Image.fromarray(np.where(dist>=0,100,221).astype('uint8')).convert('RGB')
            flat, fallback = solve(plain,poly,kind=kind)
            assert fallback['period_fallback'] and fallback['surface_used']=='flat'
            assert np.array_equal(flat,solve(plain,poly,'flat',kind)[0])
        for key in ('screen','auto','flat'):
            with patch.object(grid,'detect',side_effect=AssertionError('new scan')):
                old, a = solve(im,r,key,kind)
                out, b = solve(im,replace(r,surface_override=key),'adaptive',kind)
                assert np.array_equal(old,out) and a==b
        other = replace(r,surface_override='adaptive')
        assert np.array_equal(data,solve(im,other,'screen',kind)[0])
        auto, info = solve(im,replace(r,override=None),kind=kind)
        assert info['surface_used']=='adaptive' and np.isfinite(auto).all()
    big = api.Region(600,600,1090,1090,override=.49)
    assert solve(Image.new('L',(1200,1200),100),big)[1]['algorithm']=='simple'
    print('fallback, manual opacity, per-box modes, polygon, oversized box and outside pixels OK')


def storage(base):
    with patch.dict(os.environ, LOCALAPPDATA=str(base)):
        os.environ.pop('MANGADECENSOR_PREFS_DIR',None)
        old = bookstore.Catalog(base/'Decensor175'/'library.sqlite3')
        sid = old.create(base,'test',settings={'surface':'screen'})
        before = cb.digest(old.path)
        new = bookstore.Catalog()
        assert not new.error, new.error
        assert new.latest(base)['settings']['surface']=='screen' and new.path!=old.path
        new.touch(sid, settings={'surface':'adaptive'})
        assert bookstore.Catalog().latest(base)['settings']['surface']=='adaptive'
        assert cb.digest(old.path)==before and old.latest(base)['settings']['surface']=='screen'
    print('test library snapshot and original library integrity OK')


def exports(base, exe):
    src = base/'input'
    src.mkdir()
    entries = {}
    for n, mode in enumerate((None,'screen','adaptive','flat','auto')):
        im, r, *_ = fixture(phase=n, noise=3.5)
        p = src/f'{n}.png'
        im.save(p)
        regs = (replace(bend(r, 2), surface_override=mode),)
        entries[p.name] = annotations.snapshot(api,im,regs,(),cb.digest(p))
    def verify(job):
        assert job.surface=='adaptive_paper'
        for i, row in enumerate(job.pages):
            assert row['status'] in cb.DONE, row
            data = json.loads(job.paths(i)['detections.json'].read_text(encoding='utf8'))
            meta = data['detections'][0]
            assert meta['surface_requested']==('flat' if i==3 else 'adaptive_paper')
            page, regs = job.open_page(api,i)
            expected, info = repair.restore(page,regs,surface=job.surface,block_type=job.block_type,algorithm=job.surface)
            assert meta['period_px']==info[0]['period_px']
            if i in (0,2):
                assert abs(meta['period_px']-3.44)<.01 and meta['screen_filtered_pixels']>0
            with Image.open(job.paths(i)['clean.'+job.fmt]) as img:
                assert np.array_equal(img,expected)
    job = cb.Batch.create(src,base/'batch',marks=entries,surface='adaptive',block_type='uniform')
    stop = threading.Event()
    def pause(event,*args):
        if event=='page':stop.set()
    job.run(api,stop,pause,workers=1)
    assert job.pages[1]['status']=='pending'
    job = cb.Batch.load(job.root)
    job.run(api,workers=2)
    verify(job)
    print('parallel resume, adaptive metadata and pixels OK',flush=True)
    if exe:
        for kind in ('uniform','edge'):
            dest = base/kind
            subprocess.run([exe,'--export',src,'--marks',job.root/'batch.json','--surface','adaptive',
                            '--block-type',kind,'-j','2','-o',dest],check=True,timeout=100,
                            creationflags=subprocess.CREATE_NO_WINDOW)
            verify(cb.Batch.load(dest))
            print('EXE',kind,'adaptive exports OK',flush=True)
    assert all(cb.digest(p)==entries[p.name]['source_sha256'] for p in src.iterdir())


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ['MANGADECENSOR_PREFS_DIR'] = str(root/'prefs')
        benchmark()
        checks()
        storage(root)
        exports(root,Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None)
