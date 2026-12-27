#!/usr/bin/env python3
"""three views of the engine body with his approved no-hair head sheet, each head centred on the neck axis."""
import sys, numpy as np
from collections import deque
from PIL import Image, ImageFilter
sys.path.insert(0, "/workspace/stick/stickman_engine"); sys.path.insert(0, "/workspace/film")
from stickman import pose, draw
import stickman.head as headlib

SRC = "/downloads/head_3views-8f8a55d6.png"
S = 2
W, H = 2400 * S, 1600 * S
BG = np.array([245, 242, 235], np.uint8)
HPX = 1200 * S
GROUND = 1350 * S
HP_REF = 1200.0
VIEWS = ("front", "side", "back")
XS = {"front": 420 * S, "side": 1200 * S, "back": 1980 * S}


def bg_mask(a, tol=14):
    b = np.abs(a.astype(int) - a[0, 0].astype(int)).max(axis=2) < tol
    h, w = b.shape; seen = np.zeros(b.shape, bool); q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if b[y, x] and not seen[y, x]: seen[y, x] = True; q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if b[y, x] and not seen[y, x]: seen[y, x] = True; q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and b[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True; q.append((ny, nx))
    return seen


def cut_views():
    a = np.array(Image.open(SRC).convert("RGB"))
    hole = bg_mask(a); fg = ~hole
    cols = fg.sum(axis=0); runs = []; s = None
    for x, v in enumerate(cols > 0):
        if v and s is None: s = x
        if not v and s is not None: runs.append((s, x - 1)); s = None
    if s is not None: runs.append((s, len(cols) - 1))
    assert len(runs) == 3, runs
    out = []
    for (x0, x1) in runs:
        sub = fg[:, x0:x1 + 1]; ys = np.nonzero(sub.any(axis=1))[0]
        y0, y1 = int(ys.min()), int(ys.max()); pad = 2
        cx0, cx1 = max(0, x0 - pad), min(a.shape[1] - 1, x1 + pad)
        cy0, cy1 = max(0, y0 - pad), min(a.shape[0] - 1, y1 + pad)
        rgb = a[cy0:cy1 + 1, cx0:cx1 + 1]; ink = ~hole[cy0:cy1 + 1, cx0:cx1 + 1]
        al = (ink.astype(np.uint8) * 255)
        im = Image.fromarray(np.dstack([rgb, al])).filter(ImageFilter.GaussianBlur(0.5))
        # head square = orange fill; ears only cover a small band, so take the median extent
        orange = (rgb[..., 0] > 200) & (rgb[..., 1] > 110) & (rgb[..., 1] < 200) & (rgb[..., 2] < 110)
        iy = np.nonzero(ink.any(axis=1))[0]
        rows = range(int(iy.min() + 0.25 * len(iy)), int(iy.min() + 0.75 * len(iy)))
        lefts, rights = [], []
        for y in rows:
            xs = np.nonzero(orange[y])[0]
            if len(xs): lefts.append(xs.min()); rights.append(xs.max())
        sq_l, sq_r = float(np.median(lefts)), float(np.median(rights))
        cx = (sq_l + sq_r) / 2.0
        col = np.nonzero(ink[:, int(round(cx))])[0]
        by = float(col.max())
        ixs = np.nonzero(ink.any(axis=0))[0]
        out.append(dict(img=np.array(im), box=(int(ixs.min()), int(iy.min()), int(ixs.max()), int(iy.max())),
                        square=(sq_l, sq_r), pivot=(cx, by)))
    return out


CUTS = cut_views()
for n, v in zip(VIEWS, CUTS):
    x0, y0, x1, y1 = v["box"]
    print(n, "ink", x1 - x0 + 1, "x", y1 - y0 + 1, "square", [round(q, 1) for q in v["square"]],
          "pivot", [round(q, 1) for q in v["pivot"]])


def prep(v, frac_h=None, frac_w=None):
    x0, y0, x1, y1 = v["box"]; hh = y1 - y0 + 1; ww = x1 - x0 + 1
    sc = (frac_h * HP_REF / hh) if frac_h else (frac_w * HP_REF / ww)
    im = Image.fromarray(v["img"]).resize((max(1, round(v["img"].shape[1] * sc)),
                                           max(1, round(v["img"].shape[0] * sc))), Image.LANCZOS)
    return np.asarray(im).astype(np.float32), (v["pivot"][0] * sc, v["pivot"][1] * sc)


def render(heads, head_on=True):
    def compose(view, mouth="closed"):
        if not head_on:
            return np.zeros((2, 2, 4), np.float32), (0.0, 0.0), HP_REF
        return (*heads[view], HP_REF)
    headlib.compose = compose
    canvas = np.zeros((H, W, 3), np.uint8); canvas[:] = BG
    for view in VIEWS:
        x = XS[view]
        probe = np.zeros((H, W, 3), np.uint8); probe[:] = BG
        draw.character(probe, pose.standing(view), "base", (x, GROUND), HPX, "closed")
        rows = np.nonzero((probe != BG).any(axis=2).any(axis=1))[0]
        draw.character(canvas, pose.standing(view), "base", (x, GROUND - (int(rows.max()) + 1 - GROUND)), HPX, "closed")
    return canvas


SKIN = None


def measure(canvas, nohead):
    """neck axis from the head-less render, head square centre from the final render"""
    res = {}
    for view in VIEWS:
        x = XS[view]; band = slice(x - 300 * S, x + 300 * S)
        # neck: skin-coloured tube, take the topmost 40 rows of skin
        a = nohead[:, band]
        skin = (np.abs(a.astype(int) - np.array(draw.SKIN)).max(axis=2) < 26)
        ys = np.nonzero(skin.any(axis=1))[0]
        neck_cx = None
        if len(ys):
            top = ys.min(); rows = ys[:40]
            cs = [np.nonzero(skin[y])[0].mean() for y in rows if skin[y].any()]
            neck_cx = float(np.mean(cs)) + band.start
        b = canvas[:, band]
        orange = (b[..., 0] > 200) & (b[..., 1] > 110) & (b[..., 1] < 200) & (b[..., 2] < 110)
        iy = np.nonzero(orange.any(axis=1))[0]
        lefts, rights = [], []
        for y in range(int(iy.min() + 0.25 * len(iy)), int(iy.min() + 0.75 * len(iy))):
            xs = np.nonzero(orange[y])[0]
            if len(xs): lefts.append(xs.min()); rights.append(xs.max())
        head_cx = (np.median(lefts) + np.median(rights)) / 2.0 + band.start
        res[view] = (neck_cx, head_cx, abs(neck_cx - head_cx) / S if neck_cx else None,
                     (np.median(rights) - np.median(lefts)) / S)
    return res


def build(frac_h=None, frac_w=None, out="/workspace/film/art/chk/sheetA.png"):
    heads = {n: prep(v, frac_h, frac_w) for n, v in zip(VIEWS, CUTS)}
    canvas = render(heads, True)
    nohead = render(heads, False)
    m = measure(canvas, nohead)
    Image.fromarray(canvas).resize((W // S, H // S), Image.LANCZOS).save(out)
    for v in VIEWS:
        n, hc, d, hw = m[v]
        print("%s %s: neck_cx=%s head_cx=%.1f offset=%s head_width=%.0fpx" % (
            out.split('/')[-1], v, ("%.1f" % n) if n is not None else "None", hc,
            ("%.2f" % d) if d is not None else "None", hw))
    print("saved", out)


if __name__ == "__main__":
    build(frac_h=0.22, out="/workspace/film/art/chk/sheetA.png")
    build(frac_w=0.225, out="/workspace/film/art/chk/sheetB.png")
