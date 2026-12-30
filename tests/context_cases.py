"""Deterministic geometry-only stress cases for automatic selection."""
import cv2
import numpy as np
from PIL import Image

KINDS = ("hooks", "brush", "stripes", "pleats", "parallel", "screen", "dark", "narrow", "mixed")
SEED = 19741


def coverage(d):
    return np.clip(.5+.85*d, 0, 1)


def patch(page, cx, cy, angle, radius):
    y0, x0 = int(cy)-radius, int(cx)-radius
    tile = page[y0:y0+radius*2, x0:x0+radius*2]
    y, x = np.ogrid[:tile.shape[0], :tile.shape[1]]
    x, y = (x+x0+.5-cx).astype("f"), (y+y0+.5-cy).astype("f")
    s, c = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
    return tile, c*x+s*y, c*y-s*x, x, y


def line(u, v, x1, y1, x2, y2, cap):
    a, b = x2-x1, y2-y1
    t = np.clip(((u-x1)*a+(v-y1)*b)/(a*a+b*b), 0, 1)
    return cap-np.hypot(u-x1-t*a, v-y1-t*b)


def crossing(u, v, offset):
    return np.maximum(coverage(1.1-np.abs(u-offset+.39*v+.002*v*v)),
                      coverage(.63-np.abs(u+offset-.12*v)))


def screen(x, y, pitch):
    return .5+.5*np.cos(2*np.pi*x/pitch)*np.cos(2*np.pi*y/pitch)


def lettering(page, cx, cy, angle, rng, brush):
    tile, u, v, x, y = patch(page, cx, cy, angle, 130)
    half, thick = rng.uniform(39, 67), rng.uniform(6, 12)
    # Four connected strokes and a detached accent, including a pair of
    # parallel crossbars whose tips run into the vertical stroke.
    q = u+.03*v
    k = v+(.0006*q*q if brush else 0)
    ink = np.maximum.reduce([
        np.minimum(half-abs(q), thick-abs(k+34)),
        np.minimum(half*.86-abs(q+.07*half), thick-.8-abs(k+2)),
        np.minimum(64-abs(k-6), thick*.78-abs(q-.43*half+.14*k)),
        line(q, k, .43*half-9, 65, -12, 50, thick*.6),
        line(q, k, -half*.95, -80, -half*.69, -58, thick*.51)])
    tile[:] += coverage(ink+4)*(252-tile)
    shade = rng.uniform(55, 124)
    if brush:
        # Hatch and dry streaks move with the stroke instead of the background.
        fill = shade*(.82+.17*np.sin(k*.83)+.08*np.sin(.23*q+k*.18))
        fill += 16*np.cos(.13*q+.36*k)
        tile[:] += coverage(ink+1.4)*(21-tile)
    else:
        fill = shade*(.65+.45*screen(x, y, rng.uniform(2.95, 4.5)))
        fill *= 1-.6*crossing(q, k, 16)
    tile[:] += coverage(ink)*(fill-tile)


def fabric(page, cx, cy, angle, rng, pleats):
    tile, u, v, x, y = patch(page, cx, cy, angle, 163)
    bend = rng.uniform(.3, 3.1)
    z = v + bend*np.sin(.026*u+.39)
    side = 83-abs(u+.13*z)
    cloth = np.minimum(101-abs(z), side)
    base = 231+17*np.sin(.047*u+.013*v)
    folds = abs(z-.25*u+42)
    base -= 42*np.exp(-folds/20)
    grain = screen(x, y, rng.uniform(2.91, 4.11))
    base -= (17+8*np.cos(z*.082))*grain
    base *= 1-.77*crossing(u, z, 40)
    tile[:] += coverage(cloth+1.8)*(29-tile)
    tile[:] += coverage(cloth)*(base-tile)
    step = rng.uniform(29, 39)
    width = rng.uniform(6, 10)
    shade = rng.uniform(.31, .53)
    for j in range(-2, 3):
        depth = z-step*j
        if pleats:
            # Oblique shadow with a tapered end and a rounded fold beside it.
            a = u if j%2 else -u
            k = depth+.023*j*a
            half = width*(1-.0025*a)
            mark = np.minimum(half-abs(k), np.minimum(74+a, 69-a-1.25*k))
            dark = shade+.17*np.clip((k+width)/(2*width), 0, 1)
            tile[:] -= coverage(cloth)*20*np.exp(-abs(k+width+1)/4)
        else:
            mark = np.minimum(width-abs(depth), side-2)
            dark = shade+.06*(grain-.5)
        tile[:] *= 1-(1-dark)*coverage(np.minimum(cloth, mark))


def positives(page, cx, cy, angle, rng, kind):
    tile, u, v, x, y = patch(page, cx, cy, angle, 143)
    g = screen(x, y, rng.choice([2.976, 3.44, 3.83]))
    amplitude = 99 if kind == "screen" else 10
    mask = np.minimum(103-abs(u), 81-abs(v))
    inner = 249-9*np.sin(.061*v+.011*u)-amplitude*g
    inner *= 1-.86*crossing(u, v, 31)
    tile[:] += coverage(mask)*(inner-tile)
    h = rng.uniform(7.3, 9.1) if kind == "narrow" else rng.uniform(15, 20)
    n = 3 if kind == "parallel" else 2
    spacing = h+(6 if kind == "parallel" else 17)
    transmission = rng.uniform(.14, .215) if kind == "dark" else rng.uniform(.39, .53)
    s, c = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
    for i in range(n):
        length = rng.uniform(90, 148)
        dy = (i-(n-1)*.5)*spacing
        dx = rng.uniform(-6, 6)
        rect = np.minimum(length/2-abs(u-dx), h/2-abs(v-dy))
        tile[:] *= 1-(1-transmission)*coverage(rect)
        yield (float(cx+c*dx-s*dy), float(cy+s*dx+c*dy), float(length), float(h), float(angle))


def cases(n=4, seed=SEED, kinds=KINDS):
    """Each (seed, trial, kind) is independent, including when run in a subset."""
    for trial in range(n):
        for kind in kinds:
            rng = np.random.default_rng([seed, trial, KINDS.index(kind)])
            page = np.full((896, 800), 248, dtype="f")
            truth = []
            for j, (cx, cy) in enumerate(((202,215),(596,215),(202,661),(596,661))):
                angle = float((-31, -11, 12, 67)[j]+rng.uniform(-7,7))
                family = ("hooks","stripes","parallel","screen")[j] if kind=="mixed" else kind
                if family in ("hooks", "brush"):
                    lettering(page, cx, cy, angle, rng, family=="brush")
                elif family in ("stripes", "pleats"):
                    fabric(page, cx, cy, angle, rng, family=="pleats")
                else:
                    truth.extend(positives(page, cx, cy, angle, rng, family))
            page = cv2.GaussianBlur(page, (5,5), rng.uniform(.47,.72))
            page += rng.normal(0, 1.5, page.shape).astype("f")
            image = Image.fromarray(np.rint(page).clip(0,255).astype("uint8")).convert("RGB")
            yield kind, image, tuple(truth)


def iou(region, truth):
    x,y,w,h,a = truth
    _, overlap = cv2.rotatedRectangleIntersection(
        ((float(region.x),float(region.y)),(float(region.w),float(region.h)),float(region.angle)),
        ((x,y),(w,h),a))
    if overlap is None:
        return 0.
    area = cv2.contourArea(overlap)
    return area / max(1., w*h+region.w*region.h-area)


def matches(found, truth, minimum=.5):
    used = set()
    hits = set()
    for score, i, j in sorted(((iou(r, t), i, j) for i,r in enumerate(found)
                               for j,t in enumerate(truth)),reverse=True):
        if score < minimum:
            break
        if i not in used and j not in hits:
            used.add(i)
            hits.add(j)
    return hits
