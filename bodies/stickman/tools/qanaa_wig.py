#!/usr/bin/env python3
"""Put the user's wig (girl_short_wig_only.svg) on the head layers.

The wig file holds three outlines in one group: front, side, back (all straight-line paths).
We rasterise each one at 4x, scale it so its face box matches the head layer's face box, and
draw it over a clean skin box that keeps the eyes and nose. Canvas grows so the wig is never
clipped; the caller passes the pivot shift back to head.compose through head.CROP.
"""
import os, re, json, numpy as np
from PIL import Image, ImageDraw

SVG = '/downloads/girl_x5f_short_x5f_wig_x5f_only-f5953989.svg'
REF = '/downloads/Meta_AI_937320947_1458249076170193_8350723543636287159_n_20261228-94aae04d.webp'
DIR = 'characters/slim/head'
SS = 4
FILL, STROKE = (0x3B, 0x23, 0x14, 255), (0x1A, 0x0F, 0x08, 255)
FACE_REF = {'front': (262, 303, 424, 456), 'side': (1050, 283, 1154, 458), 'back': (1700, 283, 1810, 458)}
PATHS = {'front': [0], 'side': [2, 3], 'back': [1]}


def paths():
    s = open(SVG).read()
    out = []
    for d in re.findall(r'<path d="([^"]+)"', s):
        nums = [float(v) for v in re.findall(r'-?\d+\.?\d*', d)]
        out.append(np.array(nums).reshape(-1, 2))
    return out


def dark_marks(ref, box, keep_from=0.30, keep_to=0.80):
    x0, y0, x1, y1 = box
    sub = ref[y0:y1, x0:x1]
    m = (sub.max(2) < 110)
    m[:int((y1 - y0) * keep_from), :] = False
    m[int((y1 - y0) * keep_to):, :] = False
    return m


def build(view, P, ref):
    old = np.array(Image.open(os.path.join(DIR, '%s_head.png' % view)).convert('RGBA'))
    a = old[..., 3]
    skin = (old[..., 0] > 180) & (old[..., 1] > 90) & (old[..., 1] < 200) & (old[..., 2] < 120) & (a > 0)
    ys, xs = np.nonzero(skin)
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1      # face box, old canvas
    col = tuple(int(v) for v in old[(by0 + by1) // 2, (bx0 + bx1) // 2, :3])
    rx0, ry0, rx1, ry1 = FACE_REF[view]
    sc = (bx1 - bx0) / (rx1 - rx0)                                           # face box -> face box
    pts = np.vstack([P[i] for i in PATHS[view]])
    X0 = min(pts[:, 0].min(), rx0) - 12; X1 = max(pts[:, 0].max(), rx1) + 12
    Y0 = min(pts[:, 1].min(), ry0) - 12; Y1 = max(pts[:, 1].max(), ry1) + 12
    W2 = int(round((X1 - X0) * sc)); H2 = int(round((Y1 - Y0) * sc))
    T = lambda x, y: ((x - X0) * sc * SS, (y - Y0) * sc * SS)
    cv = Image.new('RGBA', (W2 * SS, H2 * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(cv)
    fx0, fy0 = T(rx0, ry0); fx1, fy1 = T(rx1, ry1)
    d.rectangle([fx0, fy0, fx1 - 1, fy1 + (fy1 - fy0) * 0.14], fill=col + (255,))
    marks = dark_marks(ref, (rx0, ry0, rx1, ry1))
    mi = Image.fromarray((marks * 255).astype(np.uint8)).resize((int(round(fx1 - fx0)), int(round(fy1 - fy0))), Image.LANCZOS)
    mm = np.array(mi) > 90
    lay = np.array(cv)
    reg = lay[int(fy0):int(fy0) + mm.shape[0], int(fx0):int(fx0) + mm.shape[1]]
    reg[mm] = (26, 16, 12, 255)
    lay[int(fy0):int(fy0) + mm.shape[0], int(fx0):int(fx0) + mm.shape[1]] = reg
    cv = Image.fromarray(lay); d = ImageDraw.Draw(cv)
    for i in PATHS[view]:
        q = [T(px_, py_) for px_, py_ in P[i]]
        d.polygon(q, fill=FILL)
        d.line(q + [q[0]], fill=STROKE, width=max(1, int(round(3 * sc * SS))), joint='curve')
    cv = cv.resize((W2, H2), Image.LANCZOS)
    cv.save(os.path.join(DIR, '%s_head.png' % view))
    dx, dy = int(round((rx0 - X0) * sc - bx0)), int(round((ry0 - Y0) * sc - by0))
    for state in ('closed', 'half', 'open'):
        mp = os.path.join(DIR, '%s_mouth_%s.png' % (view, state))
        if not os.path.exists(mp):
            continue
        m = Image.open(mp).convert('RGBA')
        nw = Image.new('RGBA', cv.size, (0, 0, 0, 0)); nw.paste(m, (dx, dy), m)
        nw.save(mp)
    print(view, 'mouths moved by', dx, dy)
    spec = json.load(open('characters/slim/spec.json'))
    opx = spec['head_pivot_px'][view][0] - OLD_CROP[view][0]
    opy = spec['head_pivot_px'][view][1] - OLD_CROP[view][1]
    nx = (rx0 - X0) * sc + (opx - bx0); ny = (ry0 - Y0) * sc + (opy - by0)
    new_crop = (spec['head_pivot_px'][view][0] - nx, spec['head_pivot_px'][view][1] - ny)
    print(view, 'canvas', cv.size, 'face', (bx0, by0, bx1, by1), 'scale %.3f' % sc, 'CROP', tuple(round(v, 1) for v in new_crop))


OLD_CROP = {'front': (20, 45, 385, 413), 'side': (398 - 48, 45 - 96, 750, 413), 'back': (770, 45, 1135, 413)}

if __name__ == '__main__':
    P = paths(); ref = np.array(Image.open(REF).convert('RGB'))
    for v in ('front', 'side'):
        build(v, P, ref)
