"""Exercise offline sample collection using generated ramps and rectangles."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import collect_context as cc
from clean_beta import Region


def scene():
    y, x = np.indices((850, 820))
    signal = 225.+19*np.cos(x*.086)*np.sin(y*.16)
    regs = [Region(300, 220, 130, 25, 18, origin="auto"),
            Region(370, 290, 131, 25, 18, origin="auto"),
            Region(600, 630, 126, 24, -19, origin="auto")]
    for r in regs:
        u, v = np.array(r.axes()) @ np.array([x+.5-r.x, y+.5-r.y]).reshape(2, -1)
        d = np.minimum(r.w/2-abs(u), r.h/2-abs(v)).reshape(signal.shape)
        signal *= 1-.52*np.clip(.5+d, 0, 1)
    return Image.fromarray(np.uint8(signal)).convert("RGB"), regs


def geometry():
    shape = ((150, 150), (350, 150), (350, 250), (250, 250), (250, 350), (150, 350))
    final = [Region(250, 250, 200, 200, inner_vertices=shape),
             Region(600, 300, 100, 10, 45, margin=5.), Region(0, 60, 80, 10)]
    held = [Region(470, 640, 150, 15, 23)]
    rows = [(250, 250, 200, 200, 0), (300, 300, 40, 40, 0),
            (600, 300, 100, 10, 45), (600, 300, 100, 10, -45),
            (20, 60, 40, 10, 0), (470, 640, 150, 15, 23), (220, 200, 10, 6, 0)]
    overlap, veto = cc.overlaps(rows, final, held, (820, 850))
    assert np.allclose(overlap, [.75, 0, 1, 1/19, 1, 0, .002], atol=1e-5), overlap
    assert veto[5] and veto[6] and not veto[1]


def tiers():
    im, refs = scene()
    doc = dict(image_size_wh=im.size, detections=[refs[0].json(1, {})],
               withheld=[refs[1].json(1, {})])

    def scan(image, existing, region, level):
        # One accepted true positive, one held box and two distinct negatives.
        gray = np.asarray(image.convert("L"))
        pending = [(refs[1], "ambiguous"), (refs[2], "background")]
        reserve = [(400, 400, 70, 18, 0, .31, 3)]
        return cc.bar_context.sort_candidates(gray, refs[:1], pending, [], reserve,
                                               level, existing, region)

    with patch.object(cc.auto_select, "scan", scan), patch.object(
            cc.bar_context, "islands", return_value=np.empty((0, 5))):
        _, overlap, tier, quality = cc.collect_page(im, doc, 108, False)
    assert np.array_equal(tier, [0, 1, 2])
    assert np.allclose(overlap, [1., 0., 0.])
    assert np.allclose(quality, [1., .65, .65])


def batch(folder, src, targets, status="ok", legacy=False):
    data = folder / (cc.clean_batch.LEGACY if legacy else cc.clean_batch.ENGLISH).pages / "000001"
    data.mkdir(parents=True)
    digest = cc.clean_batch.digest(src)
    doc = dict(image_size_wh=(820, 850), source_sha256=digest,
               detections=[r.json(i, {}) for i, r in enumerate(targets, 1)])
    raw = json.dumps(doc).encode()
    (data / "detections.json").write_bytes(raw)
    row = dict(name=src.name, status=status, hash=digest, count=len(targets),
               input_kind="detected", marks_hash=hashlib.sha256(raw).hexdigest())
    dest = folder / "batch.json"
    dest.write_text(json.dumps(dict(format=cc.clean_batch.FORMAT, pages=[row],
                                    source=str(src.parent))), encoding="utf8")
    return dest


def expect_error(fn, message):
    try:
        fn()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(message)


def samples(root):
    im, refs = scene()
    page = root / "page.png"
    im.save(page)
    auto = batch(root/"auto", page, refs)
    corrected = batch(root/"manual", page, refs[:2], "edited", True)
    assert not list(cc.pages([auto], manual_only=True))
    original = cc.bar_context.sort_candidates
    result = root / "samples.npz"
    with patch.object(cc.book_level, "calibrate", wraps=cc.book_level.calibrate) as calibrate:
        cc.collect([auto, corrected.parent], result)
        assert calibrate.call_count == 1
    assert cc.bar_context.sort_candidates is original
    with np.load(result, allow_pickle=False) as data:
        assert set(data.files) == {"features", "overlap", "tier", "quality"}
        n = len(data["overlap"])
        assert data["features"].shape == (n, 113)
        assert all(data[k].shape == (n,) for k in ("overlap", "tier", "quality"))
        good = data["overlap"] >= .54
        assert good.sum() == 2 and np.any(~good)
        assert (data["overlap"][~good] < .15).all()
        assert np.allclose(data["quality"], np.where(good, 1., 1.35))
        assert np.isin(data["tier"], [0, 1, 2]).all()

    moved = root / "relocated"
    moved.mkdir()
    page.rename(moved / page.name)
    assert len(list(cc.pages([auto], moved))) == 1
    expect_error(lambda: cc.pages([auto, corrected], moved), "exactly one")
    info = json.loads(auto.read_text(encoding="utf8"))
    info["pages"][0]["marks_hash"] = "wrong"
    auto.write_text(json.dumps(info), encoding="utf8")
    expect_error(lambda: cc.pages([auto], moved), "Annotation hash")
    (moved / page.name).write_bytes(b"changed")
    expect_error(lambda: cc.pages([corrected], moved), "Original hash")


if __name__ == "__main__":
    geometry()
    tiers()
    with TemporaryDirectory() as tmp:
        samples(Path(tmp))
    print("Context collection, rotated and concave IoU, deduplication, remapping and hashes OK")
