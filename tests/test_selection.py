"""增强选框回归，全部使用合成几何图和隔离目录。"""
from pathlib import Path
from threading import Event
from unittest.mock import patch
import json
import tempfile
import numpy as np
from PIL import Image, ImageDraw
import auto_select
import bar_review
import book_level
import clean_batch
import clean_beta as app
from test_recovery import pattern


def verify():
    assert book_level.consensus([[42]*12, [110], [109], [111], [112]]) in range(109, 113)
    assert book_level.consensus([[42], [41], [43], [109], [111], [112]]) is None
    assert book_level.consensus([[], [], [110]*9]) is None
    rails = np.array([[20+26*i, 62, 45, 24, 90, .95, 0] for i in range(8)], 'f')
    assert not len(bar_review.reject_grid(rails))
    assert len(bar_review.reject_grid(rails[:3])) == 3
    separate = rails[0].copy()
    separate[1] += 140
    assert np.array_equal(bar_review.reject_grid(np.vstack([rails, separate])), separate[None])
    with patch.object(bar_review, 'extra_contours', side_effect=AssertionError('重复网格不应触发补检')):
        bar_review.classify(np.full((250, 240), 106, np.uint8),
                            np.vstack([rails, separate]), [])
    # 同一灰阶偶然出现在背景上时，书内统计不应盖过与本页条带的差异。
    sample = np.array([[40, 40, 40, 16, 0, .8, 0]], 'f')
    gray = np.full((80, 80), 128, np.uint8)
    gray[:, 36:47] = 40
    def limit(local):
        return bar_review.thresholds(gray, sample, np.array([.45]), local, 128, False)[0]
    assert limit(128) < .45 < limit(114)
    # 弱细条的外侧采到亮点。只有中心灰阶分布与同页可靠参照相符才放行。
    strips = np.array([[40, 20, 60, 10, 0, .91, 0], [40, 60, 60, 10, 0, .76, 0]], 'f')
    gray.fill(90)
    gray[:, 21:36] = 38
    gray[56, 53:66] = 219
    def thin_cut():
        return bar_review.thresholds(gray, strips, np.array([.92, .39]), 90, 90, False)[1]
    assert thin_cut() < .39
    gray[57:63, 15:52] = 12
    assert thin_cut() > .39
    im = pattern(0)
    boxes = app.detect_page(im)[1]
    assert len(boxes) == 3
    assert not app.scan_more(im, boxes, 'modern')[0]
    assert len(app.scan_more(im, boxes[:1], 'modern')[0]) == 2
    assert app.detect_page(Image.new('RGB', (160, 200), 'white'))[1:] == ((), ())
    color = im.copy()
    ImageDraw.Draw(color).rectangle((540, 0, 827, 809), fill='#e12f51')
    assert not app.detect_page(color)[1]
    assert app.detect_page(im, 'legacy') == app.detect_page(im, 'modern')
    # 待定框必须在手动补检、自动扫描和落盘数据中保持分离。
    with patch.object(bar_review, 'classify', side_effect=lambda gray, primary, *args: ([], primary)):
        found, held = app.scan_more(im, (), 'modern')
        assert not found and len(held) == 3
        raw, active, pending = app.detect_page(im)
        assert not raw and not active and pending == held
    print('local verification, ambiguous pages, existing regions, grid and color guards OK', flush=True)


def batch_check(folder):
    src = folder/'pages'
    src.mkdir()
    im = pattern(0)
    for j in range(12):
        im.save(src/f'{j:02}.png')
    job = clean_batch.Batch.create(src, folder/'out', fmt='png', auto_detect=True)
    stop = Event()
    def notify(event, *args):
        if event == 'page':
            stop.set()
    with patch.object(bar_review, 'classify', side_effect=lambda gray, primary, *args: ([], primary)):
        job.run(app, stop, notify, workers=1)
    assert job.book_level in range(104, 111)
    first = job.paths(0)
    doc = json.loads(first['detections.json'].read_text('utf8'))
    assert not doc['detections'] and len(doc['withheld']) == 3
    with Image.open(first['clean.png']) as actual:
        assert np.array_equal(actual.convert('RGB'), im)
    resumed = clean_batch.Batch.load(job.root)
    assert resumed.book_level == job.book_level
    with patch.object(book_level, 'calibrate', side_effect=AssertionError('重复抽样')):
        resumed.run(app, workers=2)
    assert all(p['status'] in clean_batch.DONE for p in resumed.pages)
    assert all(p['count'] == 3 for p in resumed.pages[1:])
    print('calibration, review-only output, pause and parallel resume OK', flush=True)


if __name__ == '__main__':
    verify()
    with tempfile.TemporaryDirectory() as folder:
        batch_check(Path(folder))
