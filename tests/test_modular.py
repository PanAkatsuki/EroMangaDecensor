"""验证模块化调度和历史批次续跑。数据全部由确定的几何信号生成。"""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import annotations
import clean_batch
import clean_beta as api
import finish_restore
import noisy_paper
import repair
import surface_restore
import surfaces
from test_release import sample, assert_types
from test_white import make


def routes():
    im, boxes = sample()
    with patch.object(surface_restore, 'screen', wraps=surface_restore.screen) as texture, \
         patch.object(finish_restore, 'restore', wraps=finish_restore.restore) as finish, \
         patch.object(noisy_paper, 'restore', wraps=noisy_paper.restore) as paper:
        expected, info = repair.restore(im, boxes, block_type='uniform', surface='flat')
        assert_types(info)
        assert texture.call_count == finish.call_count == paper.call_count == 2
        assert all(c.args[0].mode == surfaces.GRID for c in texture.call_args_list)
        assert all(c.args[0].mode == surfaces.GRID for c in finish.call_args_list)

    for flow in ('v1.7', 'v1.8','v1.13','v1.14','v1.15','v1.16','v1.17','v1.18','v1.19','v1.20','v1.21','v1.22','v1.23','v1.24','v1.25'):
        result, reports = repair.restore(im, boxes, block_type='uniform', surface='flat', pipeline=flow)
        assert reports == info and np.array_equal(result, expected)

    for kind in ('edge', 'uniform'):
        im, r, *_ = make(code='plain', noise=9., drop=18., edge=kind=='edge')
        flat = replace(r, surface_override='flat')
        with patch.object(surface_restore, 'screen', side_effect=AssertionError('平涂进入纹理处理')), \
             patch.object(finish_restore, 'restore', side_effect=AssertionError('平涂进入网点收尾')):
            a, reports = repair.restore(im, [flat], block_type=kind, surface=surfaces.GRID)
            assert 'white_pixels' not in reports[0]
            alt, rep = repair.restore(im, [r], block_type=kind, surface='flat')
            assert np.array_equal(a, alt) and reports == rep
        b, info = repair.restore(im, [r], block_type=kind, surface=surfaces.GRID)
        assert info[0]['period_fallback'] and info[0]['surface_used']=='flat'
        assert info[0]['white_pixels'] > 0 and not np.array_equal(a, b)
        assert info[0]['opacity_used'] == reports[0]['opacity_used']
        unchanged, _ = repair.restore(im, [replace(r, override=0.)], block_type=kind, surface=surfaces.GRID)
        assert np.array_equal(unchanged.convert('L'), im)
    print('mixed routes, explicit flat, fallback white recovery and opacity zero OK', flush=True)


def resume():
    im, r, *_ = make(code='plain', noise=9., drop=18.)
    expected, _ = repair.restore(im, [r], block_type='uniform', surface='flat', algorithm='flat')
    with TemporaryDirectory() as temp:
        root = Path(temp)
        src = root/'pages'
        src.mkdir()
        for i in range(3):
            im.save(src/f'{i}.png')
        marks = {p.name:annotations.snapshot(api, im, [r], (), clean_batch.digest(p)) for p in src.iterdir()}
        for n, flow in enumerate((None, 'eromangadecensor-v3.0', 'eromangadecensor-v2.0', 'v1.7', 'v1.8','v1.13','v1.14','v1.15','v1.16','v1.17','v1.18','v1.19','v1.20','v1.21','v1.22','v1.23','v1.24','v1.25','v1.26','v1.0.1-preview','v1.0.2-preview','v1.0.3-preview','v1.0.4-preview','v1.0.5-preview','v1.0.6-preview','v1.0.7-preview','v1.0.8-preview','v1.0.9-preview','v1.0.10-preview','v1.0.11-preview','v1.0.12-preview','v1.0.13-preview','v1.0.14-preview','v1.0.15-preview','v1.0.16-preview','v1.0.17-preview','v1.0.18-preview','v1.0.19-preview','v1.0.20-preview','v1.0.21-preview','v1.0.22-preview','v1.0.23-preview','v1.0.24-preview','v1.0.25-preview','v1.0.26-preview','v1.0.27-preview','v1.0.28-preview','v1.0.29-preview','v1.0.30-preview','v1.0.31-preview','v1.0.32-preview','v1.0.33-preview','v1.0.34-preview','v1.0.35-preview','v1.0.36-preview','v1.0.37-preview','eromangadecensor-v1.0','eromangadecensor-v1.1-preview2','eromangadecensor-v1.1-preview3','eromangadecensor-v1.1-preview4','eromangadecensor-v1.1-preview5','eromangadecensor-v1.1-preview6','eromangadecensor-v1.1','eromangadecensor-v1.2-preview','eromangadecensor-v1.2-preview2',surfaces.CURRENT_FLOW)):
            job = clean_batch.Batch.create(src, root/str(n), marks=marks, fmt='png', block_type='uniform')
            meta = job.root/clean_batch.META
            stop = threading.Event()
            job.run(api, stop, lambda event, *_: stop.set() if event=='page' else None, workers=1)
            previous = job.paths(0)
            stored = {k:clean_batch.digest(p) for k,p in previous.items()}
            doc = json.loads(meta.read_text('utf8'))
            assert doc['pipeline'] == surfaces.CURRENT_FLOW and job.pages[1]['status']=='pending'
            if flow is None:
                doc.pop('pipeline')
            else:
                doc['pipeline'] = flow
            meta.write_text(json.dumps(doc), encoding='utf8')
            job = clean_batch.Batch.load(job.root)
            assert job.pipeline == surfaces.CURRENT_FLOW and bool(job.pipeline_note) == (flow in ('eromangadecensor-v3.0', 'eromangadecensor-v2.0','v1.7','v1.8','v1.13','v1.14','v1.15','v1.16','v1.17','v1.18','v1.19','v1.20','v1.21','v1.22','v1.23','v1.24','v1.25','v1.26','v1.0.1-preview','v1.0.2-preview','v1.0.3-preview','v1.0.4-preview','v1.0.5-preview','v1.0.6-preview','v1.0.7-preview','v1.0.8-preview','v1.0.9-preview','v1.0.10-preview','v1.0.11-preview','v1.0.12-preview','v1.0.13-preview','v1.0.14-preview','v1.0.15-preview','v1.0.16-preview','v1.0.17-preview','v1.0.18-preview','v1.0.19-preview','v1.0.20-preview','v1.0.21-preview','v1.0.22-preview','v1.0.23-preview','v1.0.24-preview','v1.0.25-preview','v1.0.26-preview','v1.0.27-preview','v1.0.28-preview','v1.0.29-preview','v1.0.30-preview','v1.0.31-preview','v1.0.32-preview','v1.0.33-preview','v1.0.34-preview','v1.0.35-preview','v1.0.36-preview','v1.0.37-preview','eromangadecensor-v1.0','eromangadecensor-v1.1-preview2','eromangadecensor-v1.1-preview3','eromangadecensor-v1.1-preview4','eromangadecensor-v1.1-preview5','eromangadecensor-v1.1-preview6','eromangadecensor-v1.1','eromangadecensor-v1.2-preview','eromangadecensor-v1.2-preview2','eromangadecensor-v1.2-preview3'))
            job.run(api, workers=2)
            assert stored == {k:clean_batch.digest(p) for k,p in previous.items()}
            for i, page in enumerate(job.pages):
                assert page['status'] in clean_batch.DONE and page['pipeline']==surfaces.CURRENT_FLOW, page
                paths = job.paths(i)
                assert json.loads(paths['detections.json'].read_text('utf8'))['pipeline']==surfaces.CURRENT_FLOW
                with Image.open(paths['clean.png']) as pic:
                    assert np.array_equal(pic.convert('RGB'), expected)
    print('current and historical batch resume, unchanged completed pages OK', flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    with np.errstate(invalid='raise', divide='raise'):
        routes()
        resume()
