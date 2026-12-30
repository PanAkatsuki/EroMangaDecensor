"""Collect local numeric training samples from explicit, completed batch exports.

Pass batch.json files or their parent directories. Keep evaluation books out.
The script never scans directories for other batches or trains a model.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from threading import Event
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import auto_select
import bar_context
import book_level
import clean_batch
import clean_beta as app


def pages(batches, source=None, manual_only=False):
    """Prefer the strongest evidence for a repeated original, once across books."""
    if source is not None and len(batches) != 1:
        raise ValueError("--source requires exactly one batch")
    unique = {}
    for index, manifest in enumerate(batches):
        manifest = Path(manifest).resolve()
        if manifest.is_dir():
            manifest = manifest / "batch.json"
        meta = json.loads(manifest.read_text("utf-8-sig"))
        if meta.get("format") != clean_batch.FORMAT:
            raise ValueError("Unsupported batch format")
        root = Path(source if source is not None else meta["source"]).resolve()
        data = clean_batch.output_layout(manifest.parent, meta).pages
        for i, row in enumerate(meta["pages"], 1):
            if row["status"] not in clean_batch.DONE:
                continue
            marks = clean_batch.checked(manifest.parent, f"{data}/{i:06}/detections.json")
            raw = marks.read_bytes()
            if "marks_hash" in row and hashlib.sha256(raw).hexdigest() != row["marks_hash"]:
                raise ValueError(f"Annotation hash mismatch on page {i}")
            doc = json.loads(raw.decode("utf-8-sig"))
            boxes = doc["detections"]
            if any(obj.get("count", len(boxes)) != len(boxes) for obj in (doc, row)):
                raise ValueError(f"Annotation count mismatch on page {i}")
            # A saved manual draft can still contain unreviewed automatic boxes.
            reviewed = row["status"] in ("checked", "edited")
            manual = row.get("input_kind") == "manual" or any(
                r.get("source") in ("manual", "edited", "snapped") for r in boxes)
            trust = 2 if reviewed else int(manual)
            if not trust and (manual_only or not boxes or row.get("input_kind") == "blank"):
                continue
            path = clean_batch.checked(root, row["name"])
            key = clean_batch.digest(path)
            if row.get("hash") != key or doc.get("source_sha256", key) != key:
                raise ValueError(f"Original hash mismatch on page {i}")
            if key not in unique or trust > unique[key][0]:
                unique[key] = (trust, index, path, doc)
    grouped = defaultdict(list)
    for trust, index, path, doc in unique.values():
        grouped[index].append((path, doc, bool(trust)))
    return grouped.values()


def clip(points, lo, hi):
    """Clip a simple polygon to an axis-aligned box, retaining concavities."""
    for axis in (0, 1):
        for edge, sign in ((lo[axis], 1), (hi[axis], -1)):
            if not len(points):
                return points
            result = []
            a = points[-1]
            for b in points:
                u, v = sign*(a[axis]-edge), sign*(b[axis]-edge)
                if (u < 0) != (v < 0):
                    result.append(a + (b-a)*(u/(u-v)))
                if v >= 0:
                    result.append(b)
                a = b
            points = np.asarray(result)
    return points


def area(points):
    return cv2.contourArea(np.asarray(points, np.float32)) if len(points) >= 3 else 0.


def outline(region, size):
    # vertices_xy and corners_xy include the repair margin. Only use the inner mask.
    points = region.inner_vertices or [region.point(s, t) for s, t in
                                       ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return clip(np.asarray(points, float), (0, 0), size)


def overlaps(rows, final, withheld, size):
    """Visible rotated IoU, plus a veto for fragments or uncertain negatives."""
    targets = []
    for pending, group in ((False, final), (True, withheld)):
        for region in group:
            poly = outline(region, size)
            weight = area(poly)
            if weight:
                targets.append((poly, weight, pending, poly.min(0), poly.max(0)))
    best = np.zeros(len(rows), dtype="f")
    veto = np.zeros(len(rows), bool)
    for i, row in enumerate(rows):
        r = app.Region(*map(float, row[:5]))
        candidate = outline(r, size)
        visible = area(candidate)
        if not visible:
            veto[i] = True
            continue
        lo, hi = candidate.min(0), candidate.max(0)
        half = np.array([r.w, r.h]) / 2
        for poly, weight, pending, left, right in targets:
            if (lo >= right).any() or (hi <= left).any():
                continue
            local = (poly-r.center()) @ np.asarray(r.axes()).T
            shared = min(area(clip(local, -half, half)), weight, visible)
            iou = shared / (visible + weight - shared)
            if not pending:
                best[i] = max(best[i], iou)
            # A long split strip or a held box can have low IoU yet contain the proposal.
            veto[i] |= shared >= .35*min(weight, visible) or (pending and iou >= .15)
    return best, veto


def collect_page(image, doc, level, manual):
    final = app.decode_marks(doc, image.size)
    withheld = [r for r, _ in app.held_from(doc, image.size)]
    samples = None

    def row(r):
        return r.x, r.y, r.w, r.h, r.angle, r.score or 0., int(r.origin == "tone_band")

    def capture(gray, active, pending, ranked, reserve_rows, book_level, existing, region):
        nonlocal samples
        n, h = len(active), len(pending)
        rows, ceiling = bar_context.pool(gray, [row(r) for r in active],
                                         [row(r) for r, _ in pending], ranked, reserve_rows, book_level)
        if len(rows):
            # All neighbors must be present when descriptors measure page context.
            features = bar_context.descriptors(gray, rows, n, ceiling)
            overlap, veto = overlaps(rows, final, withheld, image.size)
            good = overlap >= .54
            keep = good | ((overlap < .15) & ~veto)
            if keep.any():
                tier = np.repeat([0, 1, 2], [n, h, len(rows)-n-h]).astype("uint8")
                quality = np.where(good, 1., 1.35 if manual else .65).astype("f")
                samples = tuple(v[keep] for v in (features, overlap, tier, quality))
        return active, pending

    # Match the application's gate for color pages, thumbnails and empty scans.
    with patch.object(bar_context, "sort_candidates", capture):
        auto_select.scan(image, (), app.Region, level)
    return samples


def collect(batches, output, source=None, manual_only=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    chunks = []
    for group in pages(batches, source, manual_only):
        level = book_level.calibrate([p for p, _, _ in group], app.open_rgb, Event())
        for path, doc, manual in group:
            with app.open_rgb(path) as image:
                samples = collect_page(image, doc, level, manual)
            if samples is not None:
                chunks.append(samples)
    if not chunks:
        raise ValueError("No eligible monochrome candidates in the selected pages")
    arrays = dict(zip(("features", "overlap", "tier", "quality"),
                      (np.concatenate(v) for v in zip(*chunks))))
    if arrays["features"].shape[1] != 113 or not np.isfinite(arrays["features"]).all():
        raise ValueError("Unexpected context descriptors")
    with output.open("xb") as dest:
        np.savez_compressed(dest, **arrays)
    print(f"Pages with samples: {len(chunks)}, candidates: {len(arrays['tier'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Override the original directory of one batch")
    parser.add_argument("--manual-only", action="store_true",
                        help="Keep reviewed pages or pages with evidence of manual changes")
    args = parser.parse_args()
    collect(args.batches, args.output, args.source, args.manual_only)
