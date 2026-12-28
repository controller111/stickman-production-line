#!/usr/bin/env python3
"""Build the girl as a head in heads/, the same way the male heads live there.

    heads/square/girl/front.png side.png back.png        the square head with its neutral face and her long hair
    heads/square/girl/front.json side.json back.json      {"neck":[x,y]} in canvas pixels
    heads/square/girl/00_neutral.png ... 09_worried.png   the ten expressions
    heads/square/girl/README.md

The head, its brows, its black oval eyes, its nose and its neutral mouth are the sheet's own:
heads/square/head_3views-8f8a55d6.png. Nothing of that face is erased on the three views. The hair is
drawn by hand as smooth spline shapes off the character sheet she sent
(bodies/stickman/films/qanaa/assets/character_sheet.jpg): parted, the fringe swept to one side, the
face open, the mass falling past the chin onto the shoulders, the ears left clear. The expressions
re-use that face and change the mouth (and the eyes for the closed, angry, wink and crying states).

No engine file is written and no engine file is read.
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                  # bodies/stickman
REPO = os.path.dirname(os.path.dirname(ROOT))                 # repo root
SHEET = os.path.join(REPO, 'heads', 'square', 'head_3views-8f8a55d6.png')
OUT = os.path.join(REPO, 'heads', 'square', 'girl')
SS = 4
SCALE = 2.0

HEAD = {'front': (51, 93, 411, 377), 'side': (513, 77, 882, 394), 'back': (990, 93, 1350, 377)}
EARS = {'front': [(24, 223, 18, 67), (429, 223, 18, 67)], 'side': [], 'back': [(964, 223, 18, 67), (1369, 223, 18, 67)]}
# only the mouth comes off, and only on the expression sheet: the neutral mouth stays on front.png
MOUTH_BOX = (186, 348, 100, 30)

SKIN = (240, 160, 16)
FACE_W_FRONT = 163.0
HAIR = (64, 32, 16)
INK = (22, 16, 12)
TEAR = (120, 180, 230)
TONGUE = (214, 120, 140)

# eye geometry as fractions of the head box, measured on the square head sheet
EYE = dict(w=17 / 360.0, h=27 / 284.0, x=(0.370, 0.654), y=0.620)
MOUTH_Y = 0.922                                                # a touch above the sheet's mouth line,
                                                               # so a wide open mouth still clears the chin
LW = 0.0150                                                    # ink weight, of head width


def _alpha(rgb):
    """white background -> alpha; un-premultiply the anti-aliased edge"""
    f = rgb.astype(np.float32)
    a = np.clip((255.0 - f.min(2)) / 235.0, 0, 1)
    a = np.clip((a - 0.33) / 0.67, 0, 1)                       # the sheet's paper is light grey, not white
    hard = a > 0.55                                            # the sheet's art is flat: a hard edge, no halo
    out = np.zeros((rgb.shape[0], rgb.shape[1], 4), np.float32)
    safe = np.maximum(a, 1e-3)[..., None]
    out[..., :3] = np.where(hard[..., None], f, np.clip((f - (1 - a[..., None]) * 255.0) / safe, 0, 255))
    out[..., 3] = np.where(hard, 255, 0)
    return out.astype(np.uint8)


def head_layer(view, erase_mouth=False):
    """the square head as RGBA plus its face box in layer coordinates"""
    a = cv2.imread(SHEET)[..., ::-1]
    x0, y0, x1, y1 = HEAD[view]
    bx0, by0, bx1, by1 = x0, y0, x1, y1
    for (ex, ey, ew, eh) in EARS[view]:
        bx0, by0 = min(bx0, ex), min(by0, ey)
        bx1, by1 = max(bx1, ex + ew), max(by1, ey + eh)
    pad = 8
    cx0, cy0, cx1, cy1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
    sub = a[cy0:cy1, cx0:cx1].copy()
    if erase_mouth:
        ex, ey, ew, eh = MOUTH_BOX
        sx0, sy0 = max(4, ex - cx0 - 3), max(4, ey - cy0 - 3)
        sx1, sy1 = min(sub.shape[1] - 4, ex + ew - cx0 + 3), min(sub.shape[0] - 4, ey + eh - cy0 + 3)
        L = sub[sy0:sy1, sx0 - 4].astype(np.float32)
        R = sub[sy0:sy1, sx1 + 3].astype(np.float32)
        for j in range(sx0, sx1):
            t = (j - sx0 + 1) / float(sx1 - sx0 + 1)
            sub[sy0:sy1, j] = (L * (1 - t) + R * t).astype(np.uint8)
    rgba = _alpha(sub)
    # the sheet leaves a light-grey margin around each ear; it survives as a pale bracket once the
    # paper goes transparent, so clear the light pixels inside the ear's own padded window
    for (ex, ey, ew, eh) in EARS[view]:
        wx0, wy0 = ex - cx0 - 5, ey - cy0 - 5
        wx1, wy1 = ex + ew - cx0 + 5, ey + eh - cy0 + 5
        win = rgba[max(0, wy0):wy1, max(0, wx0):wx1]
        light = (win[..., :3].min(2) > 185) & (win[..., 3] > 0)
        win[light, 3] = 0
    keep = np.zeros(rgba.shape[:2], bool)
    keep[max(0, y0 - cy0 - 4):y1 - cy0 + 4, max(0, x0 - cx0 - 4):x1 - cx0 + 4] = True
    for (ex, ey, ew, eh) in EARS[view]:
        keep[max(0, ey - cy0 - 4):ey + eh - cy0 + 4, max(0, ex - cx0 - 4):ex + ew - cx0 + 4] = True
    rgba[~keep, 3] = 0                                          # nothing but the head and the ears
    box = (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)              # face box in layer coords
    return rgba, box


def _spline(pts, n=16):
    """closed Catmull-Rom through the control points -> a smooth outline"""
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


CHAR = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'character_sheet.jpg')
HAIR_HI = (98, 58, 32)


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
# up the face opening, out along the fringe, then down the outside and back under the chin. The mass is
# wider than the head and widest at the shoulders, the hem has soft tips, and the whole silhouette is
# run through a closed spline so every edge is a curve.
HAIR_RING = {
    'front': [
        (0.00, 0.99), (0.00, 0.60), (0.01, 0.24),                       # up the left side of the face
        (0.28, 0.07), (0.60, 0.02), (0.88, 0.10), (1.00, 0.22),         # the fringe, swept to the right
        (1.00, 0.60), (1.00, 0.99), (1.10, 1.00),                       # down the right side of the face
        (1.22, 1.10), (1.32, 1.34), (1.30, 1.58), (1.19, 1.64),         # right shoulder, hem tip
        (1.14, 1.34), (1.09, 0.82), (1.07, 0.32),                       # back up the outside right
        (0.82, -0.13), (0.50, -0.19), (0.19, -0.15),                    # over the crown
        (-0.09, 0.30), (-0.12, 0.82), (-0.17, 1.34),                    # down the outside left
        (-0.27, 1.64), (-0.36, 1.52), (-0.31, 1.20), (-0.19, 1.03),
        (-0.10, 1.00),                                                  # left shoulder, hem tip
    ],
    'side': [
        (0.55, 0.99), (0.55, 0.60), (0.56, 0.24),                       # up the front of the face opening
        (0.72, 0.10), (0.88, 0.06), (0.97, 0.18),                       # the fringe, swept forward
        (1.00, 0.55), (1.00, 0.99), (1.10, 1.01),                       # down the face edge
        (1.22, 1.12), (1.30, 1.34), (1.24, 1.56), (1.12, 1.60),         # the lock in front of the shoulder
        (1.08, 1.30), (1.05, 0.80), (1.02, 0.30),                       # back up the front outside
        (0.85, -0.12), (0.55, -0.22), (0.25, -0.18),                    # over the crown
        (-0.05, 0.20), (-0.10, 0.80), (-0.14, 1.35),                    # down the back of the head
        (-0.20, 1.70), (-0.08, 1.86), (0.04, 1.74), (0.06, 1.40),       # the tail, then up behind the neck
        (0.10, 1.05),
    ],
    'back': [
        (0.50, -0.22), (0.84, -0.14), (1.06, 0.18), (1.12, 0.70),       # crown to the right side
        (1.14, 1.24), (1.10, 1.66), (1.02, 1.86), (0.90, 1.74),         # right side down to the hem
        (0.82, 1.90), (0.70, 1.74), (0.58, 1.88), (0.46, 1.74),         # wavy hem
        (0.34, 1.90), (0.22, 1.74), (0.10, 1.84), (0.00, 1.62),
        (-0.10, 1.20), (-0.12, 0.70), (-0.06, 0.18), (0.18, -0.14),
    ],
}


def hair_polys(view):
    """the hair as smooth closed paths in face-box fractions; a ring on the front and side, solid on the back"""
    return [_closed_spline(p, 10) for p in [HAIR_RING[view]]]


# strand lines inside the mass, in face-box fractions, drawn a shade lighter so it reads as hair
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


def _paint_hair(cv, mask, lw, outline=True):
    a = np.array(mask)
    if not (a > 0).any():
        return cv
    if outline:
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
    if view == 'side':
        _side_face(cv, box, SS)
    m = Image.new('L', size, 0)
    d = ImageDraw.Draw(m)
    for poly in polys:
        d.polygon([((x + ox) * SS, (y + oy) * SS) for (x, y) in poly], fill=255)
    lw = max(4, int(round(LW * hw * SS)))
    cv = _paint_hair(cv, m, lw)
    # strand lines, clipped to the hair mass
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


def _side_face(cv, box, SS):
    """the sheet's side view carries its eye at the very top edge; bring it down to the front's height"""
    hx0, hy0, hx1, hy1 = box
    hw, hh = hx1 - hx0, hy1 - hy0
    lw = max(4, int(round(LW * hw * SS)))
    d = ImageDraw.Draw(cv)
    for (sx, sy, sw_, sh_) in [(806, 100, 84, 34), (812, 148, 76, 96), (766, 246, 82, 40)]:   # sheet brow, eye, mouth
        cx = (sx + sw_ / 2.0 - HEAD['side'][0]) + hx0
        cy = (sy + sh_ / 2.0 - HEAD['side'][1]) + hy0
        px = cv.getpixel((int(min(cv.size[0] - 1, (hx0 + 0.62 * hw) * SS)),
                          int(min(cv.size[1] - 1, (hy0 + 0.80 * hh) * SS))))
        d.ellipse([(cx - sw_ * 0.55) * SS, (cy - sh_ * 0.60) * SS,
                   (cx + sw_ * 0.55) * SS, (cy + sh_ * 0.60) * SS], fill=tuple(px[:3]) + (255,))
    cx, cy = hx0 + 0.90 * hw, hy0 + 0.62 * hh
    ew, eh = 0.068 * hw, 0.110 * hh
    d.ellipse([(cx - ew / 2) * SS, (cy - eh / 2) * SS, (cx + ew / 2) * SS, (cy + eh / 2) * SS], fill=INK + (255,))
    bw = 0.10 * hw
    d.arc([(cx - bw / 2) * SS, (cy - eh * 1.9) * SS, (cx + bw / 2) * SS, (cy - eh * 0.7) * SS],
          200, 340, fill=INK + (255,), width=lw)
    mx, my = hx0 + 0.87 * hw, hy0 + 0.87 * hh
    mw = 0.12 * hw
    d.arc([(mx - mw / 2) * SS, (my - mw * 0.28) * SS, (mx + mw / 2) * SS, (my + mw * 0.28) * SS],
          20, 160, fill=INK + (255,), width=lw)


def _eye(d, cx, cy, ew, eh, kind, k, lw):
    """kind: closed | happy | angry | wink | cry | wide"""
    if kind == 'closed':                                         # a flat lid line
        d.line([((cx - ew * 0.62) * k, cy * k), ((cx + ew * 0.62) * k, cy * k)], fill=INK + (255,), width=lw)
    elif kind == 'happy':                                        # ^ ^
        d.line([((cx - ew * 0.62) * k, (cy + eh * 0.16) * k), (cx * k, (cy - eh * 0.30) * k),
                ((cx + ew * 0.62) * k, (cy + eh * 0.16) * k)], fill=INK + (255,), width=lw, joint='curve')
    elif kind == 'angry':                                        # inner end low, outer end high
        s = ew * 0.75
        d.line([((cx - s) * k, (cy + eh * 0.22) * k), ((cx + s) * k, (cy - eh * 0.10) * k)],
               fill=INK + (255,), width=lw)
    elif kind == 'wink':                                         # one eye shut, the other open
        d.ellipse([(cx - ew / 2) * k, (cy - eh / 2) * k, (cx + ew / 2) * k, (cy + eh / 2) * k], fill=INK + (255,))
    elif kind == 'cry':                                          # squeezed shut, tilted
        d.line([((cx - ew * 0.60) * k, (cy - eh * 0.18) * k), ((cx + ew * 0.60) * k, (cy + eh * 0.18) * k)],
               fill=INK + (255,), width=lw)
    else:                                                        # wide: a taller oval
        d.ellipse([(cx - ew * 0.55) * k, (cy - eh * 0.75) * k, (cx + ew * 0.55) * k, (cy + eh * 0.75) * k],
                  fill=INK + (255,))


def _mouth(d, cx, cy, w, h, kind, k, lw):
    """kind: line | smile | bigsmile | frown | o | tongue | laugh | wavy | flat"""
    if kind == 'line':
        d.arc([(cx - w * 0.34) * k, (cy - h * 0.55) * k, (cx + w * 0.34) * k, (cy + h * 0.55) * k],
              25, 155, fill=INK + (255,), width=lw)
    elif kind == 'flat':
        d.line([((cx - w * 0.28) * k, cy * k), ((cx + w * 0.28) * k, cy * k)], fill=INK + (255,), width=lw)
    elif kind == 'smile':
        d.arc([(cx - w / 2) * k, (cy - h * 0.95) * k, (cx + w / 2) * k, (cy + h * 0.95) * k],
              18, 162, fill=INK + (255,), width=lw)
    elif kind == 'bigsmile':                                     # open, filled dark
        d.chord([(cx - w * 0.46) * k, (cy - h * 0.75) * k, (cx + w * 0.46) * k, (cy + h * 1.15) * k],
                0, 180, fill=INK + (255,))
    elif kind == 'frown':
        d.arc([(cx - w / 2) * k, (cy + h * 0.05) * k, (cx + w / 2) * k, (cy + h * 1.95) * k],
              200, 340, fill=INK + (255,), width=lw)
    elif kind == 'o':
        d.ellipse([(cx - w * 0.15) * k, (cy - h * 0.95) * k, (cx + w * 0.15) * k, (cy + h * 1.05) * k],
                  fill=INK + (255,))
    elif kind == 'tongue':                                       # a grin with the tongue out
        d.chord([(cx - w * 0.42) * k, (cy - h * 0.7) * k, (cx + w * 0.42) * k, (cy + h * 1.0) * k],
                0, 180, fill=INK + (255,))
        d.rounded_rectangle([(cx - w * 0.15) * k, (cy + h * 0.15) * k, (cx + w * 0.15) * k, (cy + h * 1.55) * k],
                            radius=int(w * 0.11 * k), fill=TONGUE + (255,), outline=INK + (255,), width=lw)
    elif kind == 'laugh':                                        # wide open, tongue inside
        d.chord([(cx - w * 0.50) * k, (cy - h * 1.0) * k, (cx + w * 0.50) * k, (cy + h * 1.5) * k],
                0, 180, fill=INK + (255,))
        d.rounded_rectangle([(cx - w * 0.26) * k, (cy + h * 0.35) * k, (cx + w * 0.26) * k, (cy + h * 1.25) * k],
                            radius=int(w * 0.12 * k), fill=TONGUE + (255,))
    elif kind == 'wavy':
        xs = np.linspace(cx - w * 0.34, cx + w * 0.34, 26)
        ys = cy + np.sin(np.linspace(0, 2 * np.pi, 26)) * h * 0.55
        d.line([(x * k, y * k) for x, y in zip(xs, ys)], fill=INK + (255,), width=lw, joint='curve')


EXPR = [('00_neutral', 'keep', 'line'), ('01_happy', 'keep', 'smile'), ('02_surprised', 'wide', 'o'),
        ('03_sad', 'keep', 'frown'), ('04_angry', 'angry', 'frown'), ('05_silly', 'wink', 'tongue'),
        ('06_laughing', 'happy', 'laugh'), ('07_sleepy', 'closed', 'flat'),
        ('08_crying', 'cry', 'bigsmile'), ('09_worried', 'keep', 'wavy')]


def main():
    os.makedirs(OUT, exist_ok=True)
    views = {}
    for view in ('front', 'side', 'back'):
        cv, box, org, size = build(view)
        views[view] = (cv, box)
        cv.resize(size, Image.LANCZOS).save(os.path.join(OUT, '%s.png' % view))
        neck = [int(round((box[0] + box[2]) / 2.0)), int(round(box[3]))]
        json.dump({'neck': neck}, open(os.path.join(OUT, '%s.json' % view), 'w'))
        print(view, 'canvas', size, 'face box', [int(round(v)) for v in box], 'neck', neck)
    # the ten expressions: the same face, mouth changed, eyes changed where the state calls for it
    cv, box = build('front', erase_mouth=True)[:2]
    W, H = cv.size
    hx0, hy0, hx1, hy1 = box
    hw, hh = hx1 - hx0, hy1 - hy0
    ew, eh = EYE['w'] * hw, EYE['h'] * hh
    lw = max(4, int(round(LW * hw * SS)))
    for name, eye, mouth in EXPR:
        im = cv.copy()
        d = ImageDraw.Draw(im)
        if eye != 'keep':
            for fx in EYE['x']:
                cx, cy = hx0 + fx * hw, hy0 + EYE['y'] * hh
                px = im.getpixel((int(cx * SS), int(min(H - 1, (cy + eh * 0.85)) * SS)))
                d.ellipse([(cx - ew * 0.95) * SS, (cy - eh * 0.95) * SS,
                           (cx + ew * 0.95) * SS, (cy + eh * 0.95) * SS], fill=tuple(px[:3]) + (255,))
            for i, fx in enumerate(EYE['x']):
                kind = eye
                if eye == 'wink' and i == 1:
                    kind = 'closed'
                _eye(d, hx0 + fx * hw, hy0 + EYE['y'] * hh, ew, eh, kind, SS, lw)
        _mouth(d, hx0 + 0.512 * hw, hy0 + MOUTH_Y * hh, 0.215 * hw, 0.050 * hh, mouth, SS, lw)
        if name == '08_crying':
            for fx in EYE['x']:
                d.ellipse([(hx0 + fx * hw - ew * 0.40) * SS, (hy0 + (EYE['y'] + 0.13) * hh) * SS,
                           (hx0 + fx * hw + ew * 0.40) * SS, (hy0 + (EYE['y'] + 0.24) * hh) * SS],
                          fill=TEAR + (255,), outline=INK + (255,), width=max(2, lw // 2))
        im.resize((W // SS, H // SS), Image.LANCZOS).save(os.path.join(OUT, '%s.png' % name))
    open(os.path.join(OUT, 'README.md'), 'w').write("""# heads/square/girl

Her head, built the same way as `heads/square/spiky/`.

- The head, brows, black oval eyes, nose and neutral mouth are the sheet's own:
  `heads/square/head_3views-8f8a55d6.png` (front `(51,93)-(411,377)`, side `(513,77)-(882,394)`,
  back `(990,93)-(1350,377)`).
- The hair is hand-drawn as smooth spline shapes off the character sheet she sent
  (`bodies/stickman/films/qanaa/assets/character_sheet.jpg`): parted, fringe swept to one side, face
  open from just above the brows down, the mass falling past the chin onto the shoulders, ears clear.
- `front.png`, `side.png`, `back.png` carry the neutral face. `front.json` / `side.json` /
  `back.json` are `{"neck":[x,y]}` in canvas pixels.
- `00_neutral` .. `09_worried` are the ten expressions on the front head: the mouth changes, and the
  eyes change for surprised (wide), angry, silly (wink), laughing (happy shut), sleepy (closed) and
  crying (squeezed + tears).

Rebuild with `bodies/stickman/tools/qanaa_girl_head.py`.
""")
    print('wrote', OUT)


if __name__ == '__main__':
    main()
