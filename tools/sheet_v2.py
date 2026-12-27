#!/usr/bin/env python3
"""three views of the engine body with his own no-hair head sheet (black bg), each head centred on the neck axis."""
import sys, numpy as np
from collections import deque
from PIL import Image, ImageFilter
sys.path.insert(0, "/workspace/stick/stickman_engine"); sys.path.insert(0, "/workspace/film")
from stickman import pose, draw
import stickman.head as headlib

SRC = "/downloads/1000275321-554481f4-973b6681.jpg"
S = 2
W, H = 2400 * S, 1600 * S
BG = np.array([245, 242, 235], np.uint8)
HPX = 1200 * S
GROUND = 1350 * S
HP_REF = 1200.0
HEAD_H = 0.22 * HP_REF          # head ink height, same as the last sheet
VIEWS = ("front", "side", "back")
XS = {"front": 420 * S, "side": 1200 * S, "back": 1980 * S}
SKIN = np.array(draw.SKIN, int)
print("skin", SKIN)


def key_black(a, tol=10):
    """background = dark pixels reachable from the border; keeps dark ink inside the head"""
    dark = a.max(axis=2) <= tol
    h, w = dark.shape; seen = np.zeros(dark.shape, bool); q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if dark[y, x] and not seen[y, x]: seen[y, x] = True; q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if dark[y, x] and not seen[y, x]: seen[y, x] = True; q.append((y, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and dark[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True; q.append((ny, nx))
    return seen


def orange_mask(rgb):
    return (rgb[..., 0] > 190) & (rgb[..., 1] > 90) & (rgb[..., 1] < 205) & (rgb[..., 2] < 130)


def cut_views():
    a = np.array(Image.open(SRC).convert("RGB")).astype(int)
    hole = key_black(a); fg = ~hole
    cols = fg.sum(axis=0); runs = []; s = None
    for x, v in enumerate(cols > 0):
        if v and s is None: s = x
        if not v and s is not None: runs.append((s, x - 1)); s = None
    if s is not None: runs.append((s, len(cols) - 1))
    runs = [r for r in runs if r[1] - r[0] > 30]
    assert len(runs) == 3, runs
    out = []
    for (x0, x1) in runs:
        sub = fg[:, x0:x1 + 1]; ys = np.nonzero(sub.any(axis=1))[0]
        y0, y1 = int(ys.min()), int(ys.max()); pad = 2
        cx0, cx1 = max(0, x0 - pad), min(a.shape[1] - 1, x1 + pad)
        cy0, cy1 = max(0, y0 - pad), min(a.shape[0] - 1, y1 + pad)
        rgb = a[cy0:cy1 + 1, cx0:cx1 + 1].astype(np.uint8)
        ink = fg[cy0:cy1 + 1, cx0:cx1 + 1]
        al = ink.astype(np.uint8) * 255
        im = Image.fromarray(np.dstack([rgb, al])).filter(ImageFilter.GaussianBlur(0.45))
        o = orange_mask(rgb)
        iy = np.nonzero(ink.any(axis=1))[0]
        lefts, rights = [], []
        for y in range(int(iy.min() + 0.25 * len(iy)), int(iy.min() + 0.75 * len(iy))):
            xs = np.nonzero(o[y])[0]
            if len(xs): lefts.append(xs.min()); rights.append(xs.max())
        sq_l, sq_r = float(np.median(lefts)), float(np.median(rights))
        cx = (sq_l + sq_r) / 2.0
        col = np.nonzero(ink[:, int(round(cx))])[0]
        ixs = np.nonzero(ink.any(axis=0))[0]
        out.append(dict(img=np.array(im), box=(int(ixs.min()), int(iy.min()), int(ixs.max()), int(iy.max())),
                        square=(sq_l, sq_r), pivot=[cx, float(col.max())]))
    return out


CUTS = cut_views()
for n, v in zip(VIEWS, CUTS):
    x0, y0, x1, y1 = v["box"]
    print(n, "ink", x1 - x0 + 1, "x", y1 - y0 + 1, "square", [round(q, 1) for q in v["square"]],
          "pivot", [round(q, 1) for q in v["pivot"]])


def prep(v):
    x0, y0, x1, y1 = v["box"]; hh = y1 - y0 + 1
    sc = HEAD_H / hh
    im = Image.fromarray(v["img"]).resize((max(1, round(v["img"].shape[1] * sc)),
                                           max(1, round(v["img"].shape[0] * sc))), Image.LANCZOS)
    return dict(arr=np.asarray(im).astype(np.float32),
                pivot=np.array([v["pivot"][0] * sc, v["pivot"][1] * sc]))


HEADS = {n: prep(v) for n, v in zip(VIEWS, CUTS)}


def render(heads=True, body=True, heads_only=False):
    def compose(view, mouth="closed"):
        if heads_only:
            return HEADS[view]["arr"], tuple(HEADS[view]["pivot"]), HP_REF
        if not heads:
            return np.zeros((2, 2, 4), np.float32), (0.0, 0.0), HP_REF
        return HEADS[view]["arr"], tuple(HEADS[view]["pivot"]), HP_REF
    headlib.compose = compose
    canvas = np.zeros((H, W, 3), np.uint8); canvas[:] = BG
    if body:
        for view in VIEWS:
            x = XS[view]
            probe = np.zeros((H, W, 3), np.uint8); probe[:] = BG
            draw.character(probe, pose.standing(view), "base", (x, GROUND), HPX, "closed")
            rows = np.nonzero((probe != BG).any(axis=2).any(axis=1))[0]
            draw.character(canvas, pose.standing(view), "base", (x, GROUND - (int(rows.max()) + 1 - GROUND)), HPX, "closed")
    else:
        for view in VIEWS:
            draw.character(canvas, pose.standing(view), "base", (XS[view], GROUND), HPX, "closed")
    return canvas


def measure(canvas, nohead, band=300 * S):
    res = {}
    for view in VIEWS:
        x = XS[view]; sl = slice(x - band, x + band)
        a = nohead[:, sl]
        skin = (np.abs(a.astype(int) - SKIN).max(axis=2) < 26)
        ys = np.nonzero(skin.any(axis=1))[0]
        neck_cx = float(np.mean([np.nonzero(skin[y])[0].mean() for y in ys[:40]])) + sl.start if len(ys) else None
        b = canvas[:, sl]; o = orange_mask(b)
        iy = np.nonzero(o.any(axis=1))[0]
        lefts, rights = [], []
        for y in range(int(iy.min() + 0.3 * len(iy)), int(iy.min() + 0.7 * len(iy))):
            xs = np.nonzero(o[y])[0]
            if len(xs): lefts.append(xs.min()); rights.append(xs.max())
        head_cx = (np.median(lefts) + np.median(rights)) / 2.0 + sl.start
        res[view] = dict(neck=neck_cx, head=head_cx, off=(neck_cx - head_cx) / S,
                         hw=(np.median(rights) - np.median(lefts)) / S)
    return res


nohead = render(False, True)
for it in range(4):
    heads_only = render(True, False, heads_only=True)
    m = measure(heads_only, nohead)
    print("pass%d offsets (final px):" % (it + 1), {v: round(m[v]["off"], 2) for v in VIEWS})
    if max(abs(m[v]["off"]) for v in VIEWS) <= 0.5:
        break
    for v in VIEWS:
        HEADS[v]["pivot"][0] += m[v]["off"] * S
final = render(True, True)
heads_only = render(True, False, heads_only=True)
m2 = measure(heads_only, nohead)
for v in VIEWS:
    d = m2[v]
    print("%s: neck_cx=%.1f head_cx=%.1f offset=%.2f px  head_width=%.0f px  (%.1f%% of head width)"
          % (v, d["neck"], d["head"], d["off"], d["hw"], 100 * abs(d["off"]) / d["hw"]))
Image.fromarray(final).resize((W // S, H // S), Image.LANCZOS).save("/downloads/stickman_three_views_v2.png")
print("saved /downloads/stickman_three_views_v2.png")
