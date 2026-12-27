#!/usr/bin/env python3
"""f1_b07 — the WORLD shots on his own palette.

His drawings are placed at up to 1.6x (flat ink upscales cleanly), and the frame is filled by
continuing his own edge pixels: the top row of the drawing carries upward as his sky, the bottom
row carries downward as his ground. Nothing in frame is a colour I invented.
Props he drew are placed sharp inside the composition at the same scale.
"""
import json, math, sys, subprocess, time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

FW, FH, FPS = 1080, 1920, 24
SW = 1080                                   # stage = frame: his art always reaches both side edges
K = 1.6                                     # his art, upscaled with lanczos + unsharp

ART = {
    "street": "/downloads/1000275543-ed688263-94014ca6.jpg",
    "corner": "/downloads/1000275544-37e679aa-5f3062a9.jpg",
    "awning": "/downloads/1000275545-f37c6a4c-db7f97a6.jpg",
    "scale":  "/downloads/1000275546-5fd1845b-ea424a9c.jpg",
    "lamp":   "/downloads/1000275547-183ea2df-88771526.jpg",
}

_A = {}


def keyed(name):
    """his drawing, keyed off its dark margin, cut to its own ink, at the working scale"""
    if name not in _A:
        a = np.asarray(Image.open(ART[name]).convert("RGB")).astype(np.float32)
        m = (a.max(2) > 42).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            keep = np.zeros_like(m)
            for i in range(1, n):
                if stats[i, 4] > 400:
                    keep |= (lab == i).astype(np.uint8)
            m = keep
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        rgb = a[y0:y1, x0:x1]
        al = cv2.GaussianBlur((m[y0:y1, x0:x1] * 255).astype(np.uint8), (3, 3), 0)
        kk = K
        if name in ("street", "corner", "awning"):        # a set must span the frame; a prop keeps its size
            kk = max(K, FW / float(rgb.shape[1]) * 1.06)
        im = Image.fromarray(rgb.astype(np.uint8)).resize((int(rgb.shape[1] * kk), int(rgb.shape[0] * kk)), Image.LANCZOS)
        im = im.filter(ImageFilter.UnsharpMask(radius=2, percent=55, threshold=2))
        am = Image.fromarray(al, "L").resize(im.size, Image.LANCZOS)
        _A[name] = (im, am)
    return _A[name]


PROP_BOX = {
    "p_shop":  ("awning", (0, 0, 1031, 808)),
    "p_jars":  ("awning", (0, 2737, 580, 931)),
    "p_sack":  ("awning", (1333, 2481, 731, 1187)),
    "p_lamp1": ("awning", (1195, 214, 317, 562)),
    "p_lamp2": ("awning", (1686, 252, 316, 564)),
}


def prop_img(name):
    if name in PROP_BOX:
        src, box = PROP_BOX[name]
        im, am = keyed(src)
        x, y, w, h = box
        im, am = im.crop((x, y, x + w, y + h)), am.crop((x, y, x + w, y + h))
        a = np.asarray(am).astype(np.float32)
        H, W = a.shape
        f = 20
        for i in range(f):
            g = i / float(f)
            a[i, :] *= g; a[H - 1 - i, :] *= g; a[:, i] *= g; a[:, W - 1 - i] *= g
        return im, Image.fromarray(a.astype(np.uint8), "L")
    return keyed(name)


def edges(im, am):
    """his own top and bottom edge colours, column by column"""
    a = np.asarray(im).astype(np.float32)
    m = np.asarray(am) > 100
    h, w = m.shape
    top = np.zeros((w, 3), np.float32); bot = np.zeros((w, 3), np.float32)
    n = 40
    rows = a[:n][m[:n]]                       # his own top forty rows, every opaque pixel
    sky = rows.mean(axis=0) if len(rows) else np.array([199.0, 160.0, 114.0], np.float32)
    top[:] = sky
    rows2 = a[-n:][m[-n:]]
    bot[:] = rows2.mean(axis=0) if len(rows2) else sky
    return top, bot


def compose(name, setx=0.5, bottom=1920.0, props=(), w=SW, h=FH):
    """his drawing on his own continued sky and ground: no invented colour, no panel edge"""
    im, am = keyed(name)
    sw, sh = im.size
    x0 = int(setx * w - sw / 2)
    x0 = min(0, max(w - sw, x0))          # never a band at the side: his art reaches both edges
    y1 = int(bottom)
    y0 = y1 - sh
    top, bot = edges(im, am)
    canvas = np.zeros((h, w, 3), np.float32)
    xs = np.clip(np.arange(w) - x0, 0, sw - 1)
    tcol = top[xs]; bcol = bot[xs]
    for y in range(h):
        if y < y0:
            d = (y0 - y) / max(1.0, y0)                    # 0 at the join, 1 at the frame top
            canvas[y] = tcol * (1.0 - 0.25 * d)            # his own sky, light falling off upward
        elif y < y1:
            canvas[y] = tcol                              # behind his drawing: his own sky, so the feather lands on it
        elif y >= y1:
            u = (y - y1) / max(1.0, h - y1)
            canvas[y] = bcol * (1.0 - 0.06 * u)
        else:
            canvas[y] = bcol
    base = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    a2 = np.asarray(am).astype(np.float32).copy()
    f = 150
    for i in range(min(f, sh)):
        a2[i] *= i / f                    # feather the sky join over sixty pixels
    fb = 40
    for i in range(min(fb, sh)):
        a2[sh - 1 - i] *= i / fb
    base.paste(im, (x0, y0), Image.fromarray(a2.astype(np.uint8), "L"))
    for ob, cx, cb, kk in props:
        o, oa = prop_img(ob)
        if kk != 1.0:
            o = o.resize((int(o.size[0] * kk), int(o.size[1] * kk)), Image.LANCZOS)
            oa = oa.resize(o.size, Image.LANCZOS)
        base.paste(o, (int(cx - o.size[0] / 2), int(cb - o.size[1])), oa)
    return base


def cam(st, x0, x1, u):
    x = min(max(0.0, x0 + (x1 - x0) * u), st.size[0] - FW)
    return st.crop((int(x), 0, int(x) + FW, st.size[1]))


def build():
    S = {}
    S["street"] = compose("street", setx=0.50)
    S["street_l"] = compose("street", setx=0.50, bottom=1920)
    S["street_r"] = compose("street", setx=0.74, bottom=1880)
    S["corner"] = compose("corner", setx=0.50, bottom=1900)
    S["corner_l"] = compose("corner", setx=0.26, bottom=1920)
    S["corner_r"] = compose("corner", setx=0.76, bottom=1890)
    S["awning"] = compose("street", setx=0.62, bottom=1920,
                          props=[("p_jars", SW * 0.82, 1840, 0.42), ("p_sack", SW * 0.22, 1880, 0.34)])
    S["awning_l"] = compose("corner", setx=0.28, bottom=1920,
                            props=[("p_sack", SW * 0.18, 1860, 0.36), ("p_jars", SW * 0.80, 1850, 0.40)])
    S["scale_st"] = compose("street", setx=0.50, props=[("scale", SW * 0.58, 1791, 0.20)])
    S["scale_st2"] = compose("street", setx=0.30, bottom=1900, props=[("scale", SW * 0.62, 1791, 0.20)])
    S["scale_co"] = compose("corner", setx=0.50, props=[("scale", SW * 0.34, 1818, 0.20)])
    S["scale_co2"] = compose("corner", setx=0.74, bottom=1890, props=[("scale", SW * 0.30, 1818, 0.20)])
    S["lamp_co"] = compose("corner", setx=0.62, bottom=1920)
    S["lamp_aw"] = compose("street", setx=0.30, bottom=1920,
                           props=[("p_jars", SW * 0.26, 1850, 0.40), ("p_sack", SW * 0.80, 1880, 0.34)])
    return S


SHOTS = [
    dict(t=(0.0, 5.5), st="street", x=(0.0, SW - FW)),
    dict(t=(5.5, 8.5), st="scale_st", x=(SW - FW, 0.0)),
    dict(t=(8.5, 11.5), st="scale_co", x=(0.0, SW - FW)),
    dict(t=(11.5, 17.0), st="corner", x=(SW - FW, 0.0)),
    dict(t=(17.0, 23.2), st="awning", x=(0.0, SW - FW)),
    dict(t=(23.2, 27.8), st="lamp_co", x=(SW - FW, 0.0)),
    dict(t=(27.8, 40.0), st="street_l", x=(SW - FW, 0.0)),
    dict(t=(40.0, 49.6), st="corner_l", x=(0.0, SW - FW)),
    dict(t=(49.6, 58.8), st="awning_l", x=(SW - FW, 0.0)),
    dict(t=(58.8, 72.8), st="corner_r", x=(0.0, SW - FW)),
    dict(t=(80.5, 84.6), st="scale_co2", x=(SW - FW, 0.0)),
    dict(t=(84.6, 88.5), st="lamp_aw", x=(0.0, SW - FW)),
    dict(t=(88.5, 94.0), st="corner_r", x=(SW - FW, 0.0)),
    dict(t=(94.0, 100.5), st="scale_st2", x=(0.0, SW - FW)),
    dict(t=(104.8, 110.6), st="street_r", x=(SW - FW, 0.0)),
    dict(t=(124.7, 136.0), st="lamp_co", x=(0.0, SW - FW)),
    dict(t=(136.0, 147.2), st="corner_l", x=(SW - FW, 0.0)),
    dict(t=(156.0, 159.4), st="street_r", x=(0.0, SW - FW), dark=0.72),
    dict(t=(160.6, 169.6), st="awning", x=(SW - FW, 0.0)),
    dict(t=(169.6, 174.3), st="scale_co", x=(SW - FW, 0.0)),
    dict(t=(174.3, 180.3), st="street", x=(0.0, SW - FW)),
    dict(t=(186.0, 190.8), st="corner", x=(SW - FW, 0.0)),
    dict(t=(190.8, 201.3), st="awning_l", x=(0.0, SW - FW)),
    dict(t=(201.3, 207.2), st="street_l", x=(SW - FW, 0.0)),
]

_ST = {}


def frame_at(t):
    if not _ST:
        _ST.update(build())
    s = next((q for q in SHOTS if q["t"][0] <= t < q["t"][1]), None)
    if s is None:
        s = max(SHOTS, key=lambda q: q["t"][0] if q["t"][0] <= t else -1)
    u = min(1.0, max(0.0, (t - s["t"][0]) / max(1e-3, s["t"][1] - s["t"][0])))
    im = cam(_ST[s["st"]], s["x"][0], s["x"][1], u)
    if s.get("dark"):
        im = ImageEnhance.Brightness(im).enhance(s["dark"])
    return im, s


def sheet(path="/workspace/film/art/chk/stage_sheet.png"):
    tiles = []
    for s in SHOTS:
        im, _ = frame_at((s["t"][0] + s["t"][1]) / 2)
        tiles.append(im.resize((240, 427)))
    cols = 6; rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (240 * cols, 427 * rows), (20, 16, 18))
    for i, im in enumerate(tiles):
        out.paste(im, (240 * (i % cols), 427 * (i // cols)))
    out.save(path); print("sheet", out.size)


if __name__ == "__main__":
    sheet()
