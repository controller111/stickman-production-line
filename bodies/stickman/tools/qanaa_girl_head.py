#!/usr/bin/env python3
"""Build the girl as a head in heads/, the same way the male heads live there.

    heads/square/girl/front.png side.png back.png        her head with its face and her long hair
    heads/square/girl/front.json side.json back.json      {"neck":[x,y]} in canvas pixels
    heads/square/girl/00_neutral.png ... 09_worried.png   the ten expressions
    heads/square/girl/README.md

The head and its face are cut from the girl's own sheet (bodies/stickman/films/qanaa/assets/
girl_head_3views.jpg): rounded top corners, no brows, two big vertical black oval eyes, a small nose
arc, angled ears. The tongue in that drawing is her mouth, so it is taken out of the base head and
drawn back only on 05_silly. The hair is drawn from the character sheet she sent as one closed ring
per view: face open, fringe swept to one side, the mass wider than the head and falling onto the
shoulders, no ears on the back view, and lighter strand lines inside the mass.

No engine file is written and no engine file is read.
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                  # bodies/stickman
REPO = os.path.dirname(os.path.dirname(ROOT))                 # repo root
SHEET = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'girl_head_3views.jpg')
OUT = os.path.join(REPO, 'heads', 'square', 'girl')
SS = 4

HEAD = {'front': (260, 436, 596, 777), 'side': (818, 430, 1197, 787), 'back': (1420, 427, 1754, 769)}
CROPPAD = {'front': (40, 26, 44, 23), 'side': (38, 30, 33, 23), 'back': (30, 27, 36, 31)}
TONGUE = {'front': (362, 716, 58, 52), 'side': (1100, 700, 70, 60), 'back': None}

SKIN = (240, 160, 16)
HAIR = (64, 32, 16)
HAIR_HI = (98, 58, 32)
INK = (22, 16, 12)
TEAR = (120, 180, 230)
TONGUE_C = (214, 120, 140)

# measured on her sheet: head box 336x341, eyes 20x56 at x 0.357 / 0.702, y 0.651
EYE = dict(w=20 / 336.0, h=56 / 341.0, x=(0.357, 0.702), y=0.651)
MOUTH_Y = 0.905
LW = 0.0150


def _alpha(rgb):
    """white background -> alpha; un-premultiply the anti-aliased edge"""
    f = rgb.astype(np.float32)
    a = np.clip((255.0 - f.min(2)) / 235.0, 0, 1)
    a = np.clip((a - 0.30) / 0.70, 0, 1)
    hard = a > 0.55
    out = np.zeros((rgb.shape[0], rgb.shape[1], 4), np.float32)
    safe = np.maximum(a, 1e-3)[..., None]
    out[..., :3] = np.where(hard[..., None], f, np.clip((f - (1 - a[..., None]) * 255.0) / safe, 0, 255))
    out[..., 3] = np.where(hard, 255, 0)
    return out.astype(np.uint8)


def head_layer(view, erase_mouth=False):
    """her head as RGBA plus its face box in layer coordinates"""
    a = cv2.imread(SHEET)[..., ::-1]
    x0, y0, x1, y1 = HEAD[view]
    pl, pt, pr, pb = CROPPAD[view]
    cx0, cy0, cx1, cy1 = x0 - pl, y0 - pt, x1 + pr, y1 + pb
    sub = a[cy0:cy1, cx0:cx1].copy()
    if erase_mouth and TONGUE[view]:
        ex, ey, ew, eh = TONGUE[view]
        sx0, sy0 = max(4, ex - cx0 - 3), max(4, ey - cy0 - 3)
        sx1, sy1 = min(sub.shape[1] - 4, ex + ew - cx0 + 3), min(sub.shape[0] - 4, ey + eh - cy0 + 3)
        L = sub[sy0:sy1, sx0 - 4].astype(np.float32)
        R = sub[sy0:sy1, sx1 + 3].astype(np.float32)
        for j in range(sx0, sx1):
            t = (j - sx0 + 1) / float(sx1 - sx0 + 1)
            sub[sy0:sy1, j] = (L * (1 - t) + R * t).astype(np.uint8)
    rgba = _alpha(sub)
    box = (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)
    return rgba, box


def _closed_spline(pts, n=10):
    P = np.array(pts, float)
    P = np.vstack([P[-1], P, P[0], P[1]])
    out = []
    for i in range(len(P) - 3):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


def _open_spline(pts, n=20):
    P = np.array(pts, float)
    P = np.vstack([P[0], P, P[-1]])
    out = []
    for i in range(len(P) - 3):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


# Her hair as ONE closed path per view, in face-box fractions (x 0..1 across the head, y 0..1 down it):
# up the face opening, out along the fringe, then down the outside and back under the chin.
HAIR_RING = {
    'front': [
        (0.00, 0.99), (0.00, 0.60), (0.01, 0.24),
        (0.28, 0.07), (0.60, 0.02), (0.88, 0.10), (1.00, 0.22),
        (1.00, 0.60), (1.00, 0.99), (1.10, 1.00),
        (1.22, 1.10), (1.32, 1.34), (1.30, 1.58), (1.19, 1.64),
        (1.14, 1.34), (1.09, 0.82), (1.07, 0.32),
        (0.82, -0.13), (0.50, -0.19), (0.19, -0.15),
        (-0.09, 0.30), (-0.12, 0.82), (-0.17, 1.34),
        (-0.27, 1.64), (-0.36, 1.52), (-0.31, 1.20), (-0.19, 1.03), (-0.10, 1.00),
    ],
    'side': [
        (0.55, 0.99), (0.55, 0.60), (0.56, 0.24),
        (0.72, 0.10), (0.88, 0.06), (0.97, 0.18),
        (1.00, 0.55), (1.00, 0.99), (1.10, 1.01),
        (1.22, 1.12), (1.30, 1.34), (1.24, 1.56), (1.12, 1.60),
        (1.08, 1.30), (1.05, 0.80), (1.02, 0.30),
        (0.85, -0.12), (0.55, -0.22), (0.25, -0.18),
        (-0.05, 0.20), (-0.10, 0.80), (-0.14, 1.35),
        (-0.20, 1.70), (-0.08, 1.86), (0.04, 1.74), (0.06, 1.40), (0.10, 1.05),
    ],
    'back': [
        (0.50, -0.22), (0.84, -0.14), (1.06, 0.18), (1.12, 0.70),
        (1.14, 1.24), (1.10, 1.66), (1.02, 1.86), (0.90, 1.74),
        (0.82, 1.90), (0.70, 1.74), (0.58, 1.88), (0.46, 1.74),
        (0.34, 1.90), (0.22, 1.74), (0.10, 1.84), (0.00, 1.62),
        (-0.10, 1.20), (-0.12, 0.70), (-0.06, 0.18), (0.18, -0.14),
    ],
}

STRANDS = {
    'front': [[(0.16, 0.10), (0.10, 0.45), (0.06, 0.85), (0.02, 1.30)],
              [(0.30, 0.02), (0.22, 0.40), (0.18, 0.90), (0.14, 1.45)],
              [(0.72, 0.02), (0.80, 0.40), (0.86, 0.90), (0.90, 1.45)],
              [(0.88, 0.10), (0.94, 0.50), (0.98, 0.95), (1.00, 1.40)],
              [(0.44, -0.12), (0.40, 0.02), (0.38, 0.10)]],
    'side': [[(-0.02, 0.10), (-0.08, 0.50), (-0.10, 1.00), (-0.10, 1.50)],
             [(0.10, 0.02), (0.04, 0.40), (0.02, 0.90), (0.02, 1.40)],
             [(0.24, 0.06), (0.20, 0.44), (0.18, 0.94), (0.18, 1.40)],
             [(0.40, 0.02), (0.34, 0.20), (0.30, 0.40)]],
    'back': [[(0.14, 0.10), (0.08, 0.50), (0.04, 1.00), (0.02, 1.50)],
             [(0.30, 0.02), (0.24, 0.44), (0.20, 0.96), (0.18, 1.50)],
             [(0.50, -0.04), (0.48, 0.40), (0.46, 0.96), (0.44, 1.56)],
             [(0.68, 0.02), (0.72, 0.44), (0.74, 0.96), (0.76, 1.50)],
             [(0.86, 0.10), (0.92, 0.50), (0.94, 1.00), (0.94, 1.44)]],
}


def hair_polys(view):
    return [_closed_spline(HAIR_RING[view], 10)]


def _paint_hair(cv, mask, lw):
    a = np.array(mask)
    if not (a > 0).any():
        return cv
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * lw + 1, 2 * lw + 1))
    edge = (cv2.dilate((a > 0).astype(np.uint8), ker) * 255).astype(np.uint8)
    ol = Image.new('RGBA', cv.size, INK + (0,)); ol.putalpha(Image.fromarray(edge))
    cv.alpha_composite(ol)
    sh = Image.new('RGBA', cv.size, HAIR + (0,)); sh.putalpha(Image.fromarray(a))
    cv.alpha_composite(sh)
    return cv


def build(view, erase_mouth=False):
    head, face = head_layer(view, erase_mouth)
    hx0, hy0, hx1, hy1 = face
    hw, hh = hx1 - hx0, hy1 - hy0
    polys = [[(hx0 + x * hw, hy0 + y * hh) for (x, y) in p] for p in hair_polys(view)]
    xs = [0.0, float(head.shape[1])] + [p[0] for poly in polys for p in poly]
    ys = [0.0, float(head.shape[0])] + [p[1] for poly in polys for p in poly]
    pad = 12
    ox = -min(xs) + pad; oy = -min(ys) + pad
    W = int(round(max(xs) - min(xs) + 2 * pad)); H = int(round(max(ys) - min(ys) + 2 * pad))
    size = (W * SS, H * SS)
    cv = Image.new('RGBA', size, (0, 0, 0, 0))
    him = Image.fromarray(head).resize((head.shape[1] * SS, head.shape[0] * SS), Image.LANCZOS)
    cv.paste(him, (int(ox * SS), int(oy * SS)), him)
    box = (hx0 + ox, hy0 + oy, hx1 + ox, hy1 + oy)
    m = Image.new('L', size, 0)
    d = ImageDraw.Draw(m)
    for poly in polys:
        d.polygon([((x + ox) * SS, (y + oy) * SS) for (x, y) in poly], fill=255)
    lw = max(4, int(round(LW * hw * SS)))
    cv = _paint_hair(cv, m, lw)
    st = Image.new('RGBA', size, (0, 0, 0, 0))
    ds = ImageDraw.Draw(st)
    sw = max(2, int(round(0.007 * hw * SS)))
    for pts in STRANDS[view]:
        q = _open_spline([(hx0 + x * hw, hy0 + y * hh) for (x, y) in pts], 18)
        ds.line([((x + ox) * SS, (y + oy) * SS) for (x, y) in q], fill=HAIR_HI + (240,), width=sw, joint='curve')
    sa = np.array(st)[..., 3].astype(np.float32) * (np.array(m) > 0)
    st.putalpha(Image.fromarray(sa.astype(np.uint8)))
    cv.alpha_composite(st)
    return cv, box, (ox, oy), (W, H)


def _mouth(d, cx, cy, w, h, kind, k, lw):
    """kind: line | smile | o | frown | flat | tongue | laugh | wavy | sob"""
    if kind == 'line':
        d.arc([(cx - w * 0.20) * k, (cy - h * 0.55) * k, (cx + w * 0.20) * k, (cy + h * 0.55) * k],
              25, 155, fill=INK + (255,), width=lw)
    elif kind == 'flat':
        d.line([((cx - w * 0.16) * k, cy * k), ((cx + w * 0.16) * k, cy * k)], fill=INK + (255,), width=lw)
    elif kind == 'smile':
        d.arc([(cx - w * 0.30) * k, (cy - h * 0.85) * k, (cx + w * 0.30) * k, (cy + h * 0.85) * k],
              18, 162, fill=INK + (255,), width=lw)
    elif kind == 'frown':
        d.arc([(cx - w * 0.26) * k, (cy + h * 0.10) * k, (cx + w * 0.26) * k, (cy + h * 1.85) * k],
              200, 340, fill=INK + (255,), width=lw)
    elif kind == 'o':
        d.ellipse([(cx - w * 0.09) * k, (cy - h * 0.85) * k, (cx + w * 0.09) * k, (cy + h * 0.95) * k],
                  fill=INK + (255,))
    elif kind == 'tongue':
        d.chord([(cx - w * 0.20) * k, (cy - h * 0.60) * k, (cx + w * 0.20) * k, (cy + h * 0.70) * k],
                0, 180, fill=INK + (255,))
        d.rounded_rectangle([(cx - w * 0.10) * k, (cy + h * 0.05) * k, (cx + w * 0.10) * k, (cy + h * 1.30) * k],
                            radius=int(w * 0.09 * k), fill=TONGUE_C + (255,), outline=INK + (255,), width=lw)
    elif kind == 'laugh':
        d.chord([(cx - w * 0.30) * k, (cy - h * 0.85) * k, (cx + w * 0.30) * k, (cy + h * 1.35) * k],
                0, 180, fill=INK + (255,))
        d.rounded_rectangle([(cx - w * 0.16) * k, (cy + h * 0.30) * k, (cx + w * 0.16) * k, (cy + h * 1.15) * k],
                            radius=int(w * 0.10 * k), fill=TONGUE_C + (255,))
    elif kind == 'wavy':
        xs = np.linspace(cx - w * 0.22, cx + w * 0.22, 26)
        ys = cy + np.sin(np.linspace(0, 2 * np.pi, 26)) * h * 0.45
        d.line([(x * k, y * k) for x, y in zip(xs, ys)], fill=INK + (255,), width=lw, joint='curve')
    elif kind == 'sob':
        d.ellipse([(cx - w * 0.12) * k, (cy - h * 0.30) * k, (cx + w * 0.12) * k, (cy + h * 1.10) * k],
                  fill=INK + (255,))


EXPR = [('00_neutral', 'line'), ('01_happy', 'smile'), ('02_surprised', 'o'), ('03_sad', 'frown'),
        ('04_angry', 'frown'), ('05_silly', 'tongue'), ('06_laughing', 'laugh'), ('07_sleepy', 'flat'),
        ('08_crying', 'sob'), ('09_worried', 'wavy')]


def main():
    os.makedirs(OUT, exist_ok=True)
    views = {}
    for view in ('front', 'side', 'back'):
        # the tongue comes out of the base head on every view: neutral is a plain mouth
        cv, box, org, size = build(view, erase_mouth=True)
        hx0, hy0, hx1, hy1 = box
        hw, hh = hx1 - hx0, hy1 - hy0
        lw = max(4, int(round(LW * hw * SS)))
        if view != 'back':
            d = ImageDraw.Draw(cv)
            mx = hx0 + (0.47 if view == 'front' else 0.86) * hw
            _mouth(d, mx, hy0 + MOUTH_Y * hh, 0.30 * hw, 0.060 * hh, 'line', SS, lw)
        views[view] = (cv, box)
        cv.resize(size, Image.LANCZOS).save(os.path.join(OUT, '%s.png' % view))
        neck = [int(round((box[0] + box[2]) / 2.0)), int(round(box[3]))]
        json.dump({'neck': neck}, open(os.path.join(OUT, '%s.json' % view), 'w'))
        print(view, 'canvas', size, 'face box', [int(round(v)) for v in box], 'neck', neck)
    cv, box = build('front', erase_mouth=True)[:2]
    W, H = cv.size
    hx0, hy0, hx1, hy1 = box
    hw, hh = hx1 - hx0, hy1 - hy0
    lw = max(4, int(round(LW * hw * SS)))
    for name, mouth in EXPR:
        im = cv.copy()
        d = ImageDraw.Draw(im)
        _mouth(d, hx0 + 0.47 * hw, hy0 + MOUTH_Y * hh, 0.30 * hw, 0.060 * hh, mouth, SS, lw)
        if name == '08_crying':
            for fx in EYE['x']:
                d.ellipse([(hx0 + fx * hw - 0.012 * hw) * SS, (hy0 + 0.76 * hh) * SS,
                           (hx0 + fx * hw + 0.012 * hw) * SS, (hy0 + 0.86 * hh) * SS],
                          fill=TEAR + (255,), outline=INK + (255,), width=max(2, lw // 2))
        im.resize((W // SS, H // SS), Image.LANCZOS).save(os.path.join(OUT, '%s.png' % name))
    open(os.path.join(OUT, 'README.md'), 'w').write("""# heads/square/girl

Her head, built the same way as `heads/square/spiky/`.

- Head and face: cut from her own sheet `bodies/stickman/films/qanaa/assets/girl_head_3views.jpg`.
  Rounded top corners, **no brows**, two big vertical black oval eyes (20x56 on a 336x341 head, at
  x 0.357 / 0.702 and y 0.651), a small nose arc, angled ears. The tongue in that drawing is her
  mouth, so it is taken out of the base head and drawn back only on `05_silly`.
- Hair: one closed ring per view, drawn from the character sheet she sent: face open, fringe swept to
  one side, the mass wider than the head and falling onto the shoulders, no ears on the back view,
  lighter strand lines inside.
- `front.json` / `side.json` / `back.json` are `{"neck":[x,y]}` in canvas pixels: the chin centre,
  which is the point the engine puts on the body's neck.
- `00_neutral` .. `09_worried`: the same face, mouth changed (tongue only on `05_silly`).

Rebuild with `bodies/stickman/tools/qanaa_girl_head.py`.
""")
    print('wrote', OUT)


if __name__ == '__main__':
    main()
