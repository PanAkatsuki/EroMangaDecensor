"""只读书内抽样。用跨页反复出现的亮度上限验证孤立、深色的候选框。"""
import cv2
import numpy as np
from PIL import Image
from bar_review import shortlist, interior, describe, evaluate, verifier


def sample_page(image):
    gray = np.asarray(image.convert('L'))
    if min(gray.shape) < 96:
        return []
    if max(gray.shape) > 1200:
        scale = 1200/max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    plane = cv2.GaussianBlur(gray, (3, 3), .76)
    rows = []
    for lower, upper, radius in ((9, 160, 1), (23, 137, 2), (6, 95, 2)):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        mask = cv2.inRange(cv2.dilate(plane, kernel), lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for ct in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(ct)
            if area < 115:
                continue
            (x, y), (w, h), a = cv2.minAreaRect(ct)
            if w < h:
                w, h, a = h, w, 90+a
            if w < 19 or h < 4 or area < .6*w*h or not 1.25*h <= w <= 16*h:
                continue
            rows.append((x+.5, y+.5, w+radius*2+2.2, h+radius*2+2.2, (a+90)%180-90))
    if not rows:
        return []
    short = shortlist(plane, np.asarray(rows, 'f'), 120.)
    if not len(short):
        return []
    candidates = np.column_stack((short, np.zeros(len(short)), np.full(len(short), 3))).astype('f')
    low, mid, high, top = np.percentile(interior(gray, candidates), [3, 50, 94, 99], axis=1)
    q = evaluate(describe(gray, candidates, 0.), verifier())
    valid = (q > .87) & (mid > 9) & (top-high < 32) & (high-low > 6) & (high < 175)
    return high[valid].tolist()


def consensus(samples):
    # 每页最多贡献一票，避免一页密集文字压过整本漫画。双峰明显时只用单页证据。
    points = [np.asarray(page) for page in samples if len(page)]
    if len(points) < 3:
        return None
    levels = np.arange(20., 176.)
    window = np.maximum(7., levels*.095)
    distances = np.array([np.min(abs(page[:, None]-levels), axis=0) for page in points])
    support = np.maximum(0., 1.-(distances/window)**2).sum(0)
    best = int(support.argmax())
    far = abs(levels-levels[best]) > window[best]*1.8
    if (support[best] < max(2.3, len(points)*.50)
            or support[far].max(initial=0) > .70*support[best]):
        return None
    return int(levels[best])


def calibrate(paths, open_image, stop):
    if len(paths) < 12:
        return None
    samples = []
    for i in np.linspace(0, len(paths)-1, min(len(paths), 20), dtype=int):
        if stop.is_set():
            return None
        try:
            with open_image(paths[i]) as im:
                samples.append(sample_page(im))
        except (OSError, ValueError, Image.DecompressionBombError, cv2.error):
            # 正式扫描仍由批处理单独记录该页错误，抽样不能阻塞其它页。
            continue
    return consensus(samples)
