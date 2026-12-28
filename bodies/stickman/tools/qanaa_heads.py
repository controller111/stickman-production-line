#!/usr/bin/env python3
"""The character head as layers: one skull, swappable hair / eyes / brows / mouth / ears.

    heads/square/base/{front,side,back}.png + .json     the skull box with its small nose, nothing else
    heads/square/ears/{front,side,back}.png             the ears
    heads/square/eyes/{girl,boy,closed,sleepy,crying}.{front,side}.png
    heads/square/brows/boy.{front,side}.png
    heads/square/mouth/{neutral,smile,open,sad,laugh,tongue,o}.{front,side}.png
    heads/square/hair/{long,short}/{front,side,back}.png
    heads/square/girl/    preset: base + hair/long + ears + eyes/girl + a mouth per expression
    heads/square/boy/     preset: base + hair/short + ears + eyes/boy + brows/boy + mouth/neutral
    /downloads/heads_layers.png   the illustration: every layer alone, then the two characters

Geometry and the skull come from her sheet (bodies/stickman/films/qanaa/assets/girl_head_3views.jpg):
rounded top corners, small nose bump, angled ears. Every layer of a view shares one canvas, so a
character is just the layers alpha-composited in order.

No engine file is written and no engine file is read.
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
SHEET = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'girl_head_3views.jpg')
HEADS = os.path.join(REPO, 'heads', 'square')
WIG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_cut')
# one scale for the wig, taken per sheet: our front face width over his
SS = 4

HEAD = {'front': (260, 436, 596, 777), 'side': (818, 430, 1197, 787), 'back': (1420, 427, 1754, 769)}
EARS = {'front': [(230, 585, 30, 145), (596, 585, 30, 145)],
        'side': [(1150, 560, 48, 150)],
        'back': [(1390, 560, 32, 150), (1754, 560, 32, 150)]}
TONGUE = {'front': (362, 716, 58, 52), 'side': (1100, 700, 70, 60), 'back': None}
EYEBOX = {'front': [(368, 628, 24, 60), (484, 628, 24, 60)], 'side': [(1130, 620, 30, 66)], 'back': []}

SKIN = (240, 160, 16)
HAIR = (64, 32, 16)
HAIR_HI = (98, 58, 32)
INK = (22, 16, 12)
TEAR = (120, 180, 230)
TONGUE_C = (214, 120, 140)
LW = 0.0150

EYES = {'girl': dict(w=0.0595, h=0.164, x=(0.357, 0.702), y=0.651),
        'boy': dict(w=0.047, h=0.095, x=(0.370, 0.654), y=0.620)}
MOUTH_Y = 0.905
MOUTH_X = {'front': 0.47, 'side': 0.86}


def canvas(view):
    x0, y0, x1, y1 = HEAD[view]
    hw, hh = x1 - x0, y1 - y0
    W, H = int(round(2.6 * hw)), int(round(3.0 * hh))
    return W, H, int(round((W - hw) / 2.0)), int(round(0.78 * hh)), hw, hh


def _alpha(rgb):
    f = rgb.astype(np.float32)
    a = np.clip((255.0 - f.min(2)) / 235.0, 0, 1)
    a = np.clip((a - 0.30) / 0.70, 0, 1)
    hard = a > 0.55
    out = np.zeros((rgb.shape[0], rgb.shape[1], 4), np.float32)
    safe = np.maximum(a, 1e-3)[..., None]
    out[..., :3] = np.where(hard[..., None], f, np.clip((f - (1 - a[..., None]) * 255.0) / safe, 0, 255))
    out[..., 3] = np.where(hard, 255, 0)
    return out.astype(np.uint8)


def _erase(sub, boxes, cx0, cy0):
    """fill each box by interpolating the clean pixels either side of it, row by row"""
    for (ex, ey, ew, eh) in boxes:
        sx0, sy0 = max(4, ex - cx0 - 3), max(4, ey - cy0 - 3)
        sx1, sy1 = min(sub.shape[1] - 4, ex + ew - cx0 + 3), min(sub.shape[0] - 4, ey + eh - cy0 + 3)
        L = sub[sy0:sy1, sx0 - 4].astype(np.float32)
        R = sub[sy0:sy1, sx1 + 3].astype(np.float32)
        for j in range(sx0, sx1):
            t = (j - sx0 + 1) / float(sx1 - sx0 + 1)
            sub[sy0:sy1, j] = (L * (1 - t) + R * t).astype(np.uint8)
    return sub


def base_layer(view):
    a = cv2.imread(SHEET)[..., ::-1]
    x0, y0, x1, y1 = HEAD[view]
    W, H, HX, HY, hw, hh = canvas(view)
    boxes = list(EYEBOX[view])
    if TONGUE[view]:
        boxes.append(TONGUE[view])
    sub = a[y0:y1, x0:x1].copy()
    sub = _erase(sub, boxes, x0, y0)
    rgba = _alpha(sub)
    out = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    out.paste(Image.fromarray(rgba), (HX, HY), Image.fromarray(rgba))
    if view == 'side':
        # Main's call: the side ear cannot be seated on the hair edge cleanly, so the side view drops
        # it. His ear is drawn into the side face cut, so it is erased here: the dark ear outline is
        # filled with skin, leaving a clean slab for the wig edge to sit on. The front view keeps it.
        arr = np.array(out)
        dark = ((arr[..., :3].max(2) < 90) & (arr[..., 3] > 100)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        for i in range(1, n):
            x, y, w_, h_, area = st[i]
            if 0.20 * hh < h_ < 0.55 * hh and w_ < 0.35 * hw and (x + w_ / 2.0) < HX + 0.55 * hw and y > HY + 0.25 * hh:
                # the ear sits behind the hair on his sheet: the ear's outline and the skin inside it
                # are filled with skin, so the face is one continuous slab and the wig edge sits on it
                m = (lab == i).astype(np.uint8)
                cnt = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                ear = np.zeros_like(m)
                cv2.drawContours(ear, cnt, -1, 1, -1)
                ear = cv2.dilate(ear, np.ones((5, 5), np.uint8))
                sel = (ear > 0) & (arr[..., 3] > 0)
                arr[sel] = SKIN + (255,)
                print('  side ear erased at', x, y, w_, h_)
        out = Image.fromarray(arr)
    return out


def ears_layer(view):
    a = cv2.imread(SHEET)[..., ::-1]
    x0, y0, x1, y1 = HEAD[view]
    W, H, HX, HY, hw, hh = canvas(view)
    out = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    boxes = list(EARS[view])
    if view == 'side':
        # Main's call: the side ear cannot be seated on the hair edge cleanly (it read as a tan
        # rectangle floating on the wig), so the side view drops the ear. The front view keeps it.
        return out
    for (ex, ey, ew, eh) in boxes:
        sub = a[ey:ey + eh, ex:ex + ew].copy()
        rgba = _alpha(sub)
        out.paste(Image.fromarray(rgba), (HX + ex - x0, HY + ey - y0), Image.fromarray(rgba))
    return out


def _spline(pts, n=10, closed=True):
    P = np.array(pts, float)
    if closed:
        P = np.vstack([P[-1], P, P[0], P[1]])
    else:
        P = np.vstack([P[0], P, P[-1]])
    out = []
    for i in range(len(P) - 3):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


HAIR_SHAPE = {
    'front': {
        'outer': [(0.8084, -0.0338), (0.5492, -0.0899), (0.2227, -0.0235), (0.1346, 0.0224), (-0.0053, 0.1858), (-0.0571, 0.3186), (-0.0779, 0.5739), (-0.1401, 0.6046), (-0.0779, 1.3961), (-0.0312, 1.5187), (0.0310, 1.5748), (0.0413, 1.5187), (0.1035, 1.5544), (0.1191, 1.5033), (0.1865, 1.4982), (0.2227, 1.2940), (0.4249, 1.2276), (0.4300, 1.1203), (0.5596, 1.1050), (0.5751, 1.2225), (0.7721, 1.2991), (0.8602, 1.5442), (0.9327, 1.5187), (0.9224, 1.5646), (0.9535, 1.5646), (1.0312, 1.4676), (1.0934, 1.2582), (1.1245, 0.8293), (1.1141, 0.9008), (1.0571, 0.8905), (1.0623, 0.5841), (1.1349, 0.5790), (1.1297, 0.7833), (1.1401, 0.5739), (1.0986, 0.5535), (1.0830, 0.3441), (1.0312, 0.1909), (0.9587, 0.0837)],
        'holes': [
            [(0.0776, 0.5995), (0.1916, 0.5382), (0.2486, 0.4820), (0.3419, 0.3339), (0.3678, 0.3390), (0.4404, 0.4616), (0.5596, 0.5586), (0.6425, 0.5637), (0.5596, 0.4718), (0.5596, 0.4514), (0.5855, 0.4463), (0.7617, 0.5433), (0.9172, 0.5739), (0.9224, 1.0948), (0.4041, 1.1050), (0.4093, 1.0488), (0.3782, 1.1203), (0.3367, 1.1408), (0.3108, 1.0897), (0.3212, 0.9978), (0.3730, 0.9978), (0.3678, 1.0437), (0.3834, 0.9978), (0.4300, 0.9978), (0.3212, 0.9876), (0.3057, 1.1050), (0.0932, 1.1101)],
        ],
    },
    'side': {
        'outer': [(0.9500, 0.4200), (0.9400, 0.1200), (0.8000, 0.0200), (0.5500, -0.0200), (0.2500, -0.1000), (0.0000, -0.1400), (-0.2500, -0.1000), (-0.4500, 0.0500), (-0.5500, 0.2800), (-0.5700, 0.5500), (-0.5500, 0.8000), (-0.4200, 0.9800), (-0.2400, 1.0800), (-0.3400, 1.1800), (-0.5000, 1.2600), (-0.5800, 1.3400), (-0.5200, 1.5000), (-0.4000, 1.4400), (-0.3000, 1.5400), (-0.1800, 1.4700), (-0.0500, 1.5500), (0.0800, 1.4800), (0.1800, 1.5300), (0.2600, 1.4400), (0.3000, 1.2000), (0.3800, 1.0000), (0.4400, 0.7800), (0.4600, 0.5500), (0.5000, 0.4400)],
        'holes': [
        ],
    },
    'back': {
        'outer': [(0.3736, -0.1026), (0.1325, -0.0296), (-0.0850, 0.1651), (-0.1732, 0.5252), (-0.2615, 0.5544), (-0.2497, 0.8512), (-0.1968, 0.8756), (-0.1850, 1.0751), (-0.1144, 1.2259), (0.0443, 1.3573), (0.1266, 1.4500), (0.1501, 1.4303), (0.1854, 1.4255), (0.3736, 1.4500), (0.4442, 1.4500), (0.4795, 1.4500), (0.5853, 1.4500), (0.6088, 1.4500), (0.8381, 1.4498), (0.9910, 1.2113), (1.0204, 1.2405), (0.9498, 1.4500), (1.0850, 1.3135), (1.1497, 1.1432), (1.1556, 0.8853), (1.2438, 0.8512), (1.2497, 0.6128), (1.2438, 0.8415), (1.1674, 0.8561), (1.1615, 0.5447), (1.2497, 0.5349), (1.2615, 0.6079), (1.2615, 0.5349), (1.1556, 0.5301), (1.1203, 0.2429), (0.9498, 0.0045), (0.7440, -0.0782)],
        'holes': [
        ],
    },
}


HAIR_RING = {
    'long': {
        'front': [(0.00, 0.99), (0.00, 0.60), (0.01, 0.24), (0.28, 0.07), (0.60, 0.02), (0.88, 0.10),
                  (1.00, 0.22), (1.00, 0.60), (1.00, 0.99), (1.10, 1.00), (1.22, 1.10), (1.32, 1.34),
                  (1.30, 1.58), (1.19, 1.64), (1.14, 1.34), (1.09, 0.82), (1.07, 0.32), (0.82, -0.13),
                  (0.50, -0.19), (0.19, -0.15), (-0.09, 0.30), (-0.12, 0.82), (-0.17, 1.34),
                  (-0.27, 1.64), (-0.36, 1.52), (-0.31, 1.20), (-0.19, 1.03), (-0.10, 1.00)],
        'side': [(0.55, 0.99), (0.55, 0.60), (0.56, 0.24), (0.72, 0.10), (0.88, 0.06), (0.97, 0.18),
                 (1.00, 0.55), (1.00, 0.99), (1.06, 1.06), (1.08, 1.30), (1.03, 1.44), (0.95, 1.47),
                 (0.93, 1.20), (0.94, 0.75), (0.93, 0.30), (0.80, -0.13), (0.55, -0.22), (0.25, -0.18),
                 (-0.05, 0.20), (-0.10, 0.80), (-0.14, 1.28), (-0.16, 1.50), (-0.06, 1.60),
                 (0.04, 1.50), (0.06, 1.28), (0.10, 1.04)],
        'back': [(0.50, -0.22), (0.84, -0.14), (1.06, 0.18), (1.12, 0.70), (1.14, 1.24), (1.10, 1.66),
                 (1.02, 1.86), (0.90, 1.74), (0.82, 1.90), (0.70, 1.74), (0.58, 1.88), (0.46, 1.74),
                 (0.34, 1.90), (0.22, 1.74), (0.10, 1.84), (0.00, 1.62), (-0.10, 1.20), (-0.12, 0.70),
                 (-0.06, 0.18), (0.18, -0.14)],
    },
    'short': {
        'front': [(0.00, 0.92), (0.00, 0.50), (0.01, 0.22), (0.28, 0.06), (0.60, 0.01), (0.88, 0.09),
                  (1.00, 0.20), (1.00, 0.50), (1.00, 0.92), (1.08, 0.94), (1.14, 1.02), (1.10, 1.14),
                  (0.99, 1.10), (0.96, 0.80), (0.96, 0.30), (0.82, -0.12), (0.50, -0.18), (0.19, -0.14),
                  (-0.08, 0.28), (-0.10, 0.80), (-0.12, 1.10), (-0.22, 1.14), (-0.26, 1.02),
                  (-0.20, 0.94), (-0.10, 0.92)],
        'side': [(0.55, 0.92), (0.55, 0.50), (0.56, 0.22), (0.72, 0.09), (0.88, 0.05), (0.97, 0.16),
                 (1.00, 0.50), (1.00, 0.92), (1.06, 0.98), (1.08, 1.12), (0.99, 1.14), (0.95, 0.95),
                 (0.94, 0.60), (0.90, 0.20), (0.78, -0.12), (0.55, -0.20), (0.25, -0.16), (-0.05, 0.18),
                 (-0.10, 0.60), (-0.12, 1.00), (-0.18, 1.12), (-0.24, 1.00), (-0.16, 0.92)],
        'back': [(0.50, -0.20), (0.84, -0.12), (1.04, 0.16), (1.10, 0.60), (1.10, 0.96), (1.02, 1.10),
                 (0.90, 1.02), (0.82, 1.14), (0.70, 1.02), (0.58, 1.14), (0.46, 1.02), (0.34, 1.14),
                 (0.22, 1.02), (0.10, 1.10), (0.00, 0.96), (-0.10, 0.60), (-0.12, 0.20), (0.18, -0.12)],
    },
}

STRANDS = {
    'long': {
        'front': [[(0.16, 0.10), (0.10, 0.45), (0.06, 0.85), (0.02, 1.30)],
                  [(0.30, 0.02), (0.22, 0.40), (0.18, 0.90), (0.14, 1.45)],
                  [(0.72, 0.02), (0.80, 0.40), (0.86, 0.90), (0.90, 1.45)],
                  [(0.88, 0.10), (0.94, 0.50), (0.98, 0.95), (1.00, 1.40)],
                  [(0.44, -0.12), (0.40, 0.02), (0.38, 0.10)]],
        'side': [[(-0.02, 0.10), (-0.08, 0.50), (-0.10, 1.00), (-0.10, 1.40)],
                 [(0.10, 0.02), (0.04, 0.40), (0.02, 0.90), (0.02, 1.30)],
                 [(0.24, 0.06), (0.20, 0.44), (0.18, 0.94), (0.18, 1.30)],
                 [(0.40, 0.02), (0.34, 0.20), (0.30, 0.40)]],
        'back': [[(0.14, 0.10), (0.08, 0.50), (0.04, 1.00), (0.02, 1.50)],
                 [(0.30, 0.02), (0.24, 0.44), (0.20, 0.96), (0.18, 1.50)],
                 [(0.50, -0.04), (0.48, 0.40), (0.46, 0.96), (0.44, 1.56)],
                 [(0.68, 0.02), (0.72, 0.44), (0.74, 0.96), (0.76, 1.50)],
                 [(0.86, 0.10), (0.92, 0.50), (0.94, 1.00), (0.94, 1.44)]],
    },
    'short': {
        'front': [[(0.18, 0.08), (0.12, 0.40), (0.10, 0.70), (0.08, 1.00)],
                  [(0.34, 0.00), (0.28, 0.36), (0.26, 0.70), (0.24, 1.04)],
                  [(0.70, 0.00), (0.76, 0.36), (0.80, 0.70), (0.82, 1.04)],
                  [(0.86, 0.08), (0.90, 0.40), (0.92, 0.70), (0.94, 1.00)]],
        'side': [[(-0.02, 0.08), (-0.06, 0.40), (-0.08, 0.70), (-0.08, 1.00)],
                 [(0.14, 0.02), (0.08, 0.36), (0.06, 0.70), (0.06, 1.04)],
                 [(0.30, 0.04), (0.26, 0.36), (0.24, 0.70), (0.24, 1.00)]],
        'back': [[(0.16, 0.08), (0.10, 0.40), (0.08, 0.70), (0.06, 1.00)],
                 [(0.34, 0.00), (0.30, 0.36), (0.28, 0.70), (0.26, 1.02)],
                 [(0.50, -0.04), (0.48, 0.36), (0.46, 0.70), (0.46, 1.04)],
                 [(0.66, 0.00), (0.70, 0.36), (0.72, 0.70), (0.74, 1.02)],
                 [(0.84, 0.08), (0.88, 0.40), (0.90, 0.70), (0.90, 1.00)]],
    },
}


def hair_layer(kind, view):
    if kind == 'long':
        return hair_cut_layer(view)
    W, H, HX, HY, hw, hh = canvas(view)
    size = (W * SS, H * SS)
    cv = Image.new('RGBA', size, (0, 0, 0, 0))
    m = Image.new('L', size, 0)
    d = ImageDraw.Draw(m)
    if kind == 'long' and view in HAIR_SHAPE:
        # traced from the user's own turnaround: outer silhouette minus the face opening
        sh = HAIR_SHAPE[view]
        poly = _spline(sh['outer'], 4)
        d.polygon([((HX + x * hw) * SS, (HY + y * hh) * SS) for (x, y) in poly], fill=255)
        for h in sh['holes']:
            d.polygon([((HX + x * hw) * SS, (HY + y * hh) * SS) for (x, y) in _spline(h, 4)], fill=0)
    else:
        poly = _spline(HAIR_RING[kind][view], 10)
        d.polygon([((HX + x * hw) * SS, (HY + y * hh) * SS) for (x, y) in poly], fill=255)
    a = np.array(m)
    lw = max(4, int(round(LW * hw * SS)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * lw + 1, 2 * lw + 1))
    edge = (cv2.dilate((a > 0).astype(np.uint8), ker) * 255).astype(np.uint8)
    ol = Image.new('RGBA', size, INK + (0,)); ol.putalpha(Image.fromarray(edge))
    cv.alpha_composite(ol)
    sh = Image.new('RGBA', size, HAIR + (0,)); sh.putalpha(Image.fromarray(a))
    cv.alpha_composite(sh)
    st = Image.new('RGBA', size, (0, 0, 0, 0))
    ds = ImageDraw.Draw(st)
    sw = max(2, int(round(0.007 * hw * SS)))
    if kind == 'long' and view in HAIR_SHAPE:
        # no interior stripes: flat paint, with only short soft strokes at the tips
        solid = (a > 128)
        xs = np.where(solid.any(axis=0))[0]
        if len(xs):
            x0, x1 = xs.min(), xs.max()
            for k in (2, 4, 6, 8):
                cx = int(x0 + (x1 - x0) * k / 10.0)
                col = np.where(solid[:, cx])[0]
                if len(col) == 0:
                    continue
                by = col.max()
                if by - col.min() < 0.30 * H * SS:
                    continue
                ln = 0.05 * H * SS
                ds.line([(cx - ln * 0.25, by - ln), (cx + ln * 0.15, by - ln * 0.2)],
                        fill=HAIR_HI + (150,), width=max(2, sw // 2))
    else:
        for pts in STRANDS[kind][view]:
            q = _spline([(HX + x * hw, HY + y * hh) for (x, y) in pts], 18, closed=False)
            ds.line([(x * SS, y * SS) for (x, y) in q], fill=HAIR_HI + (240,), width=sw, joint='curve')
    sa = np.array(st)[..., 3].astype(np.float32) * (a > 0)
    st.putalpha(Image.fromarray(sa.astype(np.uint8)))
    cv.alpha_composite(st)
    return cv.resize((W, H), Image.LANCZOS)



def _face_box(im):
    """her face inside a layer: the skin blob with the widest single-row run (ear tabs excluded)"""
    a = np.array(im.convert('RGBA')).astype(int)
    m = ((a[..., 3] > 128) & (np.abs(a[..., 0] - SKIN[0]) < 45)
         & (np.abs(a[..., 1] - SKIN[1]) < 50) & (np.abs(a[..., 2] - SKIN[2]) < 70)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    best, pick, run = 0, 0, 0
    for i in range(1, n):
        if st[i, 4] < 400:
            continue
        x, y, w, h, _a = st[i]
        r = 0
        for yy in range(y, y + h):
            cur = 0
            for v in m[yy, x:x + w]:
                cur = cur + 1 if v else 0
                r = max(r, cur)
        if r > best:
            best, pick, run = r, i, r
    x, y, w, h, _a = st[pick]
    return {'x0': int(x), 'y0': int(y), 'x1': int(x + w - 1), 'y1': int(y + h - 1),
            'w': int(run), 'h': int(h)}


WIG_SVG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_svg')
CORRECT = {'front': (0.707, 1.0, 0.035), 'side': (0.95, 0.92, 0.10),
           # back: his vector back is a round mass with a short tail. At 1.0 it came out 1.34
           # face-widths across against his own 1.07, i.e. a helmet over her shoulders, and it sat
           # 0.11 face-heights too high. 0.80 puts it at 1.07 and dy drops the crown to his line.
           'back': (0.80, 0.80, 0.11)}
HIS_FACE = {'front': (246.4, 300.8, 420.8, 460.8), 'side': (995.2, 281.6, 1160.0, 457.6)}


def hair_cut_layer(view):
    """his ponytail wig from his own vector file: one layer per view, rasterised at 4x, scaled to
    our head and hung from the crown. The crown sits at the same height in all three views, so the
    ponytail does not swim; her face only fixes the horizontal anchor."""
    W, H, HX, HY, hw, hh = canvas(view)
    meta = json.load(open(os.path.join(WIG_SVG, 'meta.json')))
    lay = Image.open(os.path.join(WIG_SVG, view + '.png')).convert('RGBA')
    box = meta[view]['box']
    sup = float(meta[view]['sup'])
    ours = _face_box(base_layer(view))
    sx = ours['w'] / float(HIS_FACE['front'][2] - HIS_FACE['front'][0])   # our px per vector unit
    sy = ours['h'] / float(HIS_FACE['front'][3] - HIS_FACE['front'][1])
    if view == 'front':
        anc, oursx = (HIS_FACE['front'][0] + HIS_FACE['front'][2]) / 2.0, (ours['x0'] + ours['x1']) / 2.0
    elif view == 'side':
        anc, oursx = HIS_FACE['side'][2], ours['x1']
    else:
        anc, oursx = (box[0] + box[2]) / 2.0, HX + hw / 2.0
    ox = oursx + (box[0] - anc) * sx
    # his skin top under the fringe maps onto our face top, exactly as with the loose wig
    oy = ours['y0'] - (HIS_FACE[view][1] - box[1]) * sy if view != 'back' else HY - 0.24 * hh
    w, h = max(1, int(round(lay.width * sx / sup))), max(1, int(round(lay.height * sy / sup)))
    # measured against his 10:29 sheet: hair width / face width, hair above and below the face.
    # front came out 1.46 against his 1.22, side sat 0.13 face-heights high and its tail 0.24 too
    # long, so the layer is scaled about the crown anchor and the side view dropped to his line.
    k, ky, dy = CORRECT.get(view, (1.0, 1.0, 0.0))
    if k != 1.0 or ky != 1.0:
        w, h = max(1, int(round(w * k))), max(1, int(round(h * ky)))
        ox = oursx + (ox - oursx) * k
    oy += dy * ours['h']
    big = lay.resize((w, h), Image.LANCZOS)
    out = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    out.alpha_composite(big, (int(round(ox)), int(round(oy))))
    return out


def eyes_layer(kind, view):
    W, H, HX, HY, hw, hh = canvas(view)
    im = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lw = max(3, int(round(LW * hw * SS)))
    xs = EYES['girl']['x'] if kind in ('girl', 'closed', 'sleepy', 'crying') else EYES['boy']['x']
    yy = EYES['girl']['y'] if kind in ('girl', 'closed', 'sleepy', 'crying') else EYES['boy']['y']
    ew = (EYES['girl']['w'] if kind in ('girl', 'closed', 'sleepy', 'crying') else EYES['boy']['w']) * hw
    eh = (EYES['girl']['h'] if kind in ('girl', 'closed', 'sleepy', 'crying') else EYES['boy']['h']) * hh
    if view == 'back':
        return im.resize((W, H), Image.LANCZOS)
    px = xs if view == 'front' else (0.90,)
    for fx in px:
        cx, cy = (HX + fx * hw) * SS, (HY + yy * hh) * SS
        if kind in ('girl', 'boy'):
            d.ellipse([cx - ew * SS / 2, cy - eh * SS / 2, cx + ew * SS / 2, cy + eh * SS / 2], fill=INK + (255,))
        elif kind == 'closed':
            d.line([(cx - ew * 0.62 * SS, cy), (cx + ew * 0.62 * SS, cy)], fill=INK + (255,), width=lw)
        elif kind == 'sleepy':
            d.line([(cx - ew * 0.60 * SS, cy + eh * 0.10 * SS), (cx + ew * 0.60 * SS, cy + eh * 0.10 * SS)],
                   fill=INK + (255,), width=lw)
            d.arc([cx - ew * 0.55 * SS, cy - eh * 0.55 * SS, cx + ew * 0.55 * SS, cy + eh * 0.30 * SS],
                  200, 340, fill=INK + (255,), width=max(2, lw // 2))
        elif kind == 'crying':
            d.line([(cx - ew * 0.55 * SS, cy - eh * 0.15 * SS), (cx + ew * 0.55 * SS, cy + eh * 0.15 * SS)],
                   fill=INK + (255,), width=lw)
            d.ellipse([cx - ew * 0.30 * SS, cy + eh * 0.45 * SS, cx + ew * 0.30 * SS, cy + eh * 1.05 * SS],
                      fill=TEAR + (255,), outline=INK + (255,), width=max(2, lw // 2))
    return im.resize((W, H), Image.LANCZOS)


def brows_layer(view, weight='thick'):
    W, H, HX, HY, hw, hh = canvas(view)
    im = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lw = max(3, int(round((0.012 if weight == 'thick' else 0.0075) * hw * SS)))
    if view == 'back':
        return im.resize((W, H), Image.LANCZOS)
    xs = (EYES['girl']['x'] if weight == 'thin' else EYES['boy']['x']) if view == 'front' else (0.90,)
    bw = (0.20 if weight == 'thin' else 0.215) * hw
    for fx in xs:
        cx = (HX + fx * hw) * SS
        cy = (HY + ((EYES['girl']['y'] if weight == 'thin' else EYES['boy']['y']) - 0.145) * hh) * SS
        d.arc([cx - bw / 2 * SS, cy - 0.05 * hh * SS, cx + bw / 2 * SS, cy + 0.06 * hh * SS],
              200, 340, fill=INK + (255,), width=lw)
    return im.resize((W, H), Image.LANCZOS)


def mouth_layer(kind, view):
    W, H, HX, HY, hw, hh = canvas(view)
    im = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
    if view == 'back':
        return im.resize((W, H), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    lw = max(4, int(round(LW * hw * SS)))
    cx = (HX + MOUTH_X[view] * hw) * SS
    cy = (HY + MOUTH_Y * hh) * SS
    w = 0.30 * hw * SS
    h = 0.060 * hh * SS
    if kind == 'neutral':
        d.arc([cx - w * 0.20, cy - h * 0.55, cx + w * 0.20, cy + h * 0.55], 25, 155, fill=INK + (255,), width=lw)
    elif kind == 'smile':
        d.arc([cx - w * 0.30, cy - h * 0.85, cx + w * 0.30, cy + h * 0.85], 18, 162, fill=INK + (255,), width=lw)
    elif kind == 'sad':
        d.arc([cx - w * 0.26, cy + h * 0.10, cx + w * 0.26, cy + h * 1.85], 200, 340, fill=INK + (255,), width=lw)
    elif kind == 'o':
        d.ellipse([cx - w * 0.09, cy - h * 0.85, cx + w * 0.09, cy + h * 0.95], fill=INK + (255,))
    elif kind == 'open':
        d.chord([cx - w * 0.20, cy - h * 0.60, cx + w * 0.20, cy + h * 0.70], 0, 180, fill=INK + (255,))
    elif kind == 'tongue':
        d.chord([cx - w * 0.20, cy - h * 0.60, cx + w * 0.20, cy + h * 0.70], 0, 180, fill=INK + (255,))
        d.rounded_rectangle([cx - w * 0.10, cy + h * 0.05, cx + w * 0.10, cy + h * 1.30],
                            radius=int(w * 0.09), fill=TONGUE_C + (255,), outline=INK + (255,), width=lw)
    elif kind == 'laugh':
        d.chord([cx - w * 0.30, cy - h * 0.85, cx + w * 0.30, cy + h * 1.35], 0, 180, fill=INK + (255,))
        d.rounded_rectangle([cx - w * 0.16, cy + h * 0.30, cx + w * 0.16, cy + h * 1.15],
                            radius=int(w * 0.10), fill=TONGUE_C + (255,))
    return im.resize((W, H), Image.LANCZOS)


def compose(layers):
    out = Image.new('RGBA', layers[0].size, (0, 0, 0, 0))
    for l in layers:
        out.alpha_composite(l)
    return out


PRESET = {
    'girl': dict(hair='long', eyes='girl', brows=False),
    'boy': dict(hair='short', eyes='boy', brows='thick'),
}
GIRL_EXPR = [('00_neutral', 'neutral', None), ('01_happy', 'smile', None), ('02_surprised', 'o', None),
             ('03_sad', 'sad', None), ('04_angry', 'sad', None), ('05_silly', 'tongue', None),
             ('06_laughing', 'laugh', None), ('07_sleepy', 'neutral', 'sleepy'),
             ('08_crying', 'open', 'crying'), ('09_worried', 'open', None)]


def save(im, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path)


def main():
    for view in ('front', 'side', 'back'):
        save(base_layer(view), os.path.join(HEADS, 'base', view + '.png'))
        save(ears_layer(view), os.path.join(HEADS, 'ears', view + '.png'))
        W, H, HX, HY, hw, hh = canvas(view)
        json.dump({'neck': [int(round(HX + hw / 2.0)), int(round(HY + hh))]},
                  open(os.path.join(HEADS, 'base', view + '.json'), 'w'))
        for kind in ('long', 'short'):
            save(hair_layer(kind, view), os.path.join(HEADS, 'hair', kind, view + '.png'))
    for kind in ('girl', 'boy', 'closed', 'sleepy', 'crying'):
        for view in ('front', 'side'):
            save(eyes_layer(kind, view), os.path.join(HEADS, 'eyes', kind + '.' + view + '.png'))
    for view in ('front', 'side'):
        for w in ('thick', 'thin'):
            save(brows_layer(view, w), os.path.join(HEADS, 'brows', w + '.' + view + '.png'))
    for kind in ('neutral', 'smile', 'open', 'sad', 'laugh', 'tongue', 'o'):
        for view in ('front', 'side'):
            save(mouth_layer(kind, view), os.path.join(HEADS, 'mouth', kind + '.' + view + '.png'))
    # the two presets, built only from the layers
    for name, cfg in PRESET.items():
        for view in ('front', 'side', 'back'):
            ls = ([base_layer(view), ears_layer(view), hair_layer(cfg['hair'], view)]
                  if view != 'front' else [base_layer(view), hair_layer(cfg['hair'], view), ears_layer(view)])
            if view != 'back':
                ls.append(eyes_layer(cfg['eyes'], view))
                if cfg['brows']:
                    ls.append(brows_layer(view, cfg['brows']))
                ls.append(mouth_layer('neutral', view))
            save(compose(ls), os.path.join(HEADS, name, view + '.png'))
            W, H, HX, HY, hw, hh = canvas(view)
            json.dump({'neck': [int(round(HX + hw / 2.0)), int(round(HY + hh))]},
                      open(os.path.join(HEADS, name, view + '.json'), 'w'))
    # her ten expressions: the same preset, mouth swapped (eyes swapped for sleepy / crying)
    for tag, mouth, eyek in GIRL_EXPR:
        ls = [base_layer('front'), hair_layer('long', 'front'), ears_layer('front'),
              eyes_layer(eyek or 'girl', 'front'), mouth_layer(mouth, 'front')]
        save(compose(ls), os.path.join(HEADS, 'girl', tag + '.png'))
    open(os.path.join(HEADS, 'README.md'), 'w').write("""# heads/square

One skull, and everything else as a swappable layer. A character is a composition, not a separate head.

- `base/`  the skull box with its small nose bump, nothing else (front/side/back + `{"neck":[x,y]}`)
- `hair/`  `long`, `short`
- `eyes/`  `girl`, `boy`, `closed`, `sleepy`, `crying`
- `brows/` `boy` (the girl has none)
- `mouth/` `neutral`, `smile`, `open`, `sad`, `laugh`, `tongue`, `o`
- `ears/`
- `girl/`, `boy/`  presets: base + hair + ears + eyes (+ brows) + mouth. `girl/` also carries the ten
  expressions `00_neutral` .. `09_worried`.

Every layer of a view shares one canvas, so a character is just the layers alpha-composited in the
order base, hair, ears, eyes, brows, mouth. Built by `bodies/stickman/tools/qanaa_heads.py`.
""")
    print('layers written to', HEADS)


if __name__ == '__main__':
    main()
