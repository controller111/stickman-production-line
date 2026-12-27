#!/usr/bin/env python3
"""three views of the same figure: engine body + his head with the hair removed."""
import sys, numpy as np
from PIL import Image
sys.path.insert(0, "/workspace/stick/stickman_engine"); sys.path.insert(0, "/workspace/film")
from stickman import pose, draw
import stickman.head as headlib

S = 2                      # supersample factor
W, H = 2400 * S, 1600 * S
BG = (245, 242, 235)
HPX = 1200 * S
GROUND = 1350 * S


def despeck(im, min_area=120):
    """drop stray ink specks left over from the hair key"""
    from collections import deque
    a = np.array(im); dark = a[..., :3].sum(axis=2) < 250; H, W = dark.shape
    seen = np.zeros_like(dark); 
    for y0, x0 in zip(*np.nonzero(dark)):
        if seen[y0, x0]: continue
        q = deque([(y0, x0)]); seen[y0, x0] = True; pts = []
        while q:
            y, x = q.popleft(); pts.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and dark[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; q.append((ny, nx))
        if len(pts) < min_area:
            for y, x in pts: a[y, x, 3] = 0
    return Image.fromarray(a)


def head_img(view):
    im = despeck(Image.open(f"/workspace/film/heads/nohair_{view}.png").convert("RGBA"))
    a = np.array(im); ys, xs = np.nonzero(a[..., 3] > 8)
    sc = (0.225 * 1200) / float(xs.max() - xs.min() + 1)
    im = im.resize((max(1, round(im.size[0] * sc)), max(1, round(im.size[1] * sc))), Image.LANCZOS)
    nx = (xs.min() + 0.42 * (xs.max() - xs.min())) * sc
    ny = (ys.max() - 0.005 * (ys.max() - ys.min() + 1)) * sc
    return np.asarray(im).astype(np.float32), (float(nx), float(ny))


HEADS = {v: head_img(v) for v in ("front", "side", "back")}
headlib.compose = lambda view, mouth="closed": (*HEADS[view], 1200.0)

canvas = np.zeros((H, W, 3), np.uint8); canvas[:] = BG
for view, x in (("front", 420 * S), ("side", 1200 * S), ("back", 1980 * S)):
    probe = np.zeros((H, W, 3), np.uint8); probe[:] = BG
    draw.character(probe, pose.standing(view), "base", (x, GROUND), HPX, "closed")
    rows = np.nonzero((probe != np.array(BG, np.uint8)).any(axis=2).any(axis=1))[0]
    dy = int(rows.max()) + 1 - GROUND
    draw.character(canvas, pose.standing(view), "base", (x, GROUND - dy), HPX, "closed")
    cols = np.nonzero((probe != np.array(BG, np.uint8)).any(axis=2).any(axis=0))[0]
    print(view, "ink rows", int(rows.min()), int(rows.max()), "cols", int(cols.min()), int(cols.max()))

out = Image.fromarray(canvas).resize((W // S, H // S), Image.LANCZOS)
out.save("/downloads/stickman_three_views.png")
print("saved", out.size)
