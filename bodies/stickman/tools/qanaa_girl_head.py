#!/usr/bin/env python3
"""Build the girl as a head in heads/, the same way the male heads live there.

    heads/square/girl/front.png side.png back.png        the square head with her long hair, no expression
    heads/square/girl/front.json side.json back.json      {"neck":[x,y]} in canvas pixels
    heads/square/girl/00_neutral.png ... 09_worried.png   the ten expressions
    heads/square/girl/README.md

Head shape, ears and nose come from heads/square/head_3views-8f8a55d6.png (the bare square head
sheet). Hair comes from the character sheet the user sent, traced to polygons so it stays crisp at
head scale. Eyes and mouth are drawn here in the sheet's style: a solid black oval eye, a closed
arc for sleep, a slanted line for sad, and the mouth shapes restyled from
expressions_eyes_mouth_brows_only.svg.

No engine file is written and no engine file is read.
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                  # bodies/stickman
REPO = os.path.dirname(os.path.dirname(ROOT))                 # repo root
SHEET = os.path.join(REPO, 'heads', 'square', 'head_3views-8f8a55d6.png')
CHAR = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'character_sheet.jpg')
OUT = os.path.join(REPO, 'heads', 'square', 'girl')
SS = 4
SCALE = 2.0

HEAD = {'front': (51, 93, 411, 377), 'side': (513, 77, 882, 394), 'back': (990, 93, 1350, 377)}
EARS = {'front': [(24, 223, 18, 67), (429, 223, 18, 67)], 'side': [], 'back': [(964, 223, 18, 67), (1369, 223, 18, 67)]}
# the front's drawn brows, eyes and mouth come off so the expressions can be drawn; the side keeps
# the sheet's own brow, eye and mouth, which are the reference art
ERASE = {'front': [(145, 224, 77, 19), (246, 225, 78, 14), (176, 257, 17, 27), (278, 257, 17, 27), (211, 359, 50, 9)],
         'side': [], 'back': []}
CHARFACE = {'front': (262, 304, 426, 458), 'side': (1050, 285, 1156, 460), 'back': (1631, 304, 1794, 457)}
CHARFIG = {'front': (200, 200, 490, 700), 'side': (890, 200, 1180, 700), 'back': (1560, 200, 1850, 700)}

SKIN = (240, 160, 16)
HAIR = (64, 32, 16)
HAIR_HI = (96, 56, 30)
INK = (22, 16, 12)

# eye geometry as fractions of the head box, measured on the square head sheet
EYE = dict(w=17 / 360.0, h=27 / 284.0, x=(0.370, 0.654), y=0.620)
MOUTH_Y = 0.930
LW = 0.0135                                                    # outline weight, of head width


def _alpha(rgb):
    """white background -> alpha; un-premultiply the anti-aliased edge"""
    f = rgb.astype(np.float32)
    a = np.clip((255.0 - f.min(2)) / 235.0, 0, 1)
    # the sheet's paper is a very light grey, not pure white: anything under a third of the way to the
    # ink is paper, so it goes fully transparent instead of leaving a faint veil
    a = np.clip((a - 0.33) / 0.67, 0, 1)
    hard = a > 0.55                                        # the sheet's art is flat: a hard edge, no halo
    out = np.zeros((rgb.shape[0], rgb.shape[1], 4), np.float32)
    safe = np.maximum(a, 1e-3)[..., None]
    out[..., :3] = np.where(hard[..., None], f, np.clip((f - (1 - a[..., None]) * 255.0) / safe, 0, 255))
    out[..., 3] = np.where(hard, 255, 0)
    return out.astype(np.uint8)


def head_layer(view):
    """the bare square head, features erased, as RGBA plus its box in layer coordinates"""
    a = cv2.imread(SHEET)[..., ::-1]
    x0, y0, x1, y1 = HEAD[view]
    bx0, by0, bx1, by1 = x0, y0, x1, y1
    for (ex, ey, ew, eh) in EARS[view]:
        bx0, by0 = min(bx0, ex), min(by0, ey)
        bx1, by1 = max(bx1, ex + ew), max(by1, ey + eh)
    pad = 8
    cx0, cy0, cx1, cy1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
    sub = a[cy0:cy1, cx0:cx1].copy()
    # fill each erased box row by row, interpolating between the clean pixels either side of it: the
    # sheet's face is a smooth gradient, so this leaves no flat scar and no copied feature
    for (ex, ey, ew, eh) in ERASE[view]:
        sx0, sy0 = max(4, ex - cx0 - 3), max(4, ey - cy0 - 3)
        sx1, sy1 = min(sub.shape[1] - 4, ex + ew - cx0 + 3), min(sub.shape[0] - 4, ey + eh - cy0 + 3)
        L = sub[sy0:sy1, sx0 - 4].astype(np.float32)
        R = sub[sy0:sy1, sx1 + 3].astype(np.float32)
        for j in range(sx0, sx1):
            t = (j - sx0 + 1) / float(sx1 - sx0 + 1)
            sub[sy0:sy1, j] = (L * (1 - t) + R * t).astype(np.uint8)
    rgba = _alpha(sub)
    box = (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)             # face box in layer coords
    return rgba, box


def hair_mask(view):
    """her hair as a binary mask, cropped to its own bbox -> (mask, x0, y0) in sheet coordinates"""
    a = cv2.imread(CHAR)[..., ::-1]
    fx0, fy0, fx1, fy1 = CHARFIG[view]
    sub = a[fy0:fy1, fx0:fx1]
    r, g, b = [sub[..., i].astype(int) for i in range(3)]
    m = ((np.maximum(np.maximum(r, g), b) < 170) & ((r - b) > 25) & (r > 40)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    if n > 1:
        big = 1 + int(np.argmax(st[1:, 4]))
        if st[big][4] >= 500:
            keep[lab == big] = 255
    ys, xs = np.nonzero(keep)
    if not len(xs):
        return None, 0, 0
    x0, y0 = xs.min(), ys.min()
    return keep[y0:ys.max() + 1, x0:xs.max() + 1], x0 + fx0, y0 + fy0


def build(view):
    head, face = head_layer(view)
    hx0, hy0, hx1, hy1 = face
    hw, hh = hx1 - hx0, hy1 - hy0
    fx0, fy0, fx1, fy1 = CHARFACE[view]
    sx = hw / float(fx1 - fx0); sy = hh / float(fy1 - fy0)
    hm, hmx, hmy = hair_mask(view)
    # uniform scale on the face height, the hair's face opening centred on the head's face box
    s = hh / float(fy1 - fy0)
    if view == 'side':
        s *= 0.88
    ccx, ccy = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
    hcx, hcy = (hx0 + hx1) / 2.0, (hy0 + hy1) / 2.0
    tx, ty = hcx - ccx * s, hcy - ccy * s
    hw_px = int(round(hm.shape[1] * s)); hh_px = int(round(hm.shape[0] * s))
    hair = cv2.resize(hm, (hw_px, hh_px), interpolation=cv2.INTER_CUBIC)
    hair = (hair > 110).astype(np.uint8) * 255
    # the traced mask is ragged at the strand tips; close it up and smooth the edge so the head does
    # not come out with a chewed hem
    hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    hair = cv2.medianBlur(hair, 7)
    pad_ = cv2.copyMakeBorder(hair, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = pad_.copy(); mkk = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mkk, (0, 0), 255)
    hair = np.maximum(pad_, cv2.bitwise_not(ff))[1:-1, 1:-1]     # fill the holes the flood cannot reach
    hx, hy = hmx * s + tx, hmy * s + ty                    # hair bbox top-left in head-layer coords
    # nothing but the fringe may sit inside the face: a strand that lands on the chin or the cheek is
    # the sheet's shoulder lock, not head hair
    fx0_, fy0_ = int(hx0 - hx), int(hy0 - hy)
    fx1_, fy1_ = int(hx1 - hx), int(hy1 - hy)
    cut = int(hy0 + 0.42 * hh - hy)
    if view != 'back' and 0 <= fx0_ < fx1_ <= hair.shape[1]:
        hair[max(0, cut):max(0, fy1_), max(0, fx0_):fx1_] = 0
    # canvas: head box + hair extents, padded
    xs = [0, head.shape[1], hx, hx + hw_px]
    ys = [0, head.shape[0], hy, hy + hh_px]
    ox, oy = -min(xs) + 10, -min(ys) + 10
    W = int(max(xs) - min(xs) + 20); H = int(max(ys) - min(ys) + 20)
    cv = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(cv)
    # head first, hair over it: the traced hair covers only hair, so the face stays clear
    him = Image.fromarray(head).resize((head.shape[1] * SS, head.shape[0] * SS), Image.LANCZOS)
    cv.paste(him, (int(ox * SS), int(oy * SS)), him)
    lw = max(3, int(round(LW * hw)))
    # the hair as a solid shape plus an outline that sits just outside it
    big = Image.new('RGBA', cv.size, (0, 0, 0, 0))
    hm_img = Image.fromarray(hair).resize((hw_px * SS, hh_px * SS), Image.LANCZOS)
    hm_img = hm_img.point(lambda v: 255 if v > 110 else 0)
    shape = Image.new('RGBA', (hw_px * SS, hh_px * SS), HAIR + (0,))
    shape.putalpha(hm_img)
    big.paste(shape, (int((hx + ox) * SS), int((hy + oy) * SS)), shape)
    hmk = np.array(hm_img)
    edge = (cv2.dilate((hmk > 0).astype(np.uint8), np.ones((lw * 2 + 1,) * 2, np.uint8)) > 0) & ~(hmk > 0)
    ol = Image.new('RGBA', (hw_px * SS, hh_px * SS), INK + (0,))
    ol.putalpha(Image.fromarray((edge * 255).astype(np.uint8)))
    big.paste(ol, (int((hx + ox) * SS), int((hy + oy) * SS)), ol)
    cv.alpha_composite(big)
    box = (hx0 + ox, hy0 + oy, hx1 + ox, hy1 + oy)
    return cv, box, (ox, oy), (W, H)


def _eye(d, cx, cy, ew, eh, kind, k):
    """kind: oval | closed | sad"""
    if kind == 'oval':
        d.ellipse([(cx - ew / 2) * k, (cy - eh / 2) * k, (cx + ew / 2) * k, (cy + eh / 2) * k], fill=INK + (255,))
    elif kind == 'closed':
        w, h = ew * 1.25, eh * 0.42
        d.arc([(cx - w / 2) * k, (cy - h) * k, (cx + w / 2) * k, (cy + h) * k], 200, 340,
              fill=INK + (255,), width=max(2, int(0.011 * k * 360 * 2)))
    else:                                                        # sad: a slanted line, outer end high
        s = ew * 0.9
        d.line([(cx - s / 2) * k, (cy + eh * 0.18) * k, (cx + s / 2) * k, (cy - eh * 0.18) * k],
               fill=INK + (255,), width=max(2, int(0.011 * k * 360 * 2)))


def _mouth(d, cx, cy, w, h, kind, k, lw):
    """kind: line | smile | frown | open | small | wavy | tongue | laugh"""
    if kind == 'line':                                           # the sheet's own neutral mouth: a shallow arc
        d.arc([(cx - w / 2) * k, (cy - h * 0.5) * k, (cx + w / 2) * k, (cy + h * 0.5) * k], 25, 155,
              fill=INK + (255,), width=lw)
    elif kind == 'smile':
        d.arc([(cx - w / 2) * k, (cy - h) * k, (cx + w / 2) * k, (cy + h) * k], 20, 160, fill=INK + (255,), width=lw)
    elif kind == 'frown':
        d.arc([(cx - w / 2) * k, (cy) * k, (cx + w / 2) * k, (cy + 2 * h) * k], 200, 340, fill=INK + (255,), width=lw)
    elif kind == 'open':
        d.ellipse([(cx - w * 0.30) * k, (cy - h * 0.8) * k, (cx + w * 0.30) * k, (cy + h * 0.8) * k],
                  fill=INK + (255,))
    elif kind == 'small':
        d.ellipse([(cx - w * 0.18) * k, (cy - h * 0.6) * k, (cx + w * 0.18) * k, (cy + h * 0.6) * k],
                  fill=INK + (255,))
    elif kind == 'wavy':
        xs = np.linspace(cx - w / 2, cx + w / 2, 24)
        ys = cy + np.sin(np.linspace(0, 2 * np.pi, 24)) * h * 0.55
        d.line([(x * k, y * k) for x, y in zip(xs, ys)], fill=INK + (255,), width=lw, joint='curve')
    elif kind == 'tongue':
        d.line([(cx - w / 2) * k, cy * k, (cx + w / 2) * k, cy * k], fill=INK + (255,), width=lw)
        d.rounded_rectangle([(cx - w * 0.13) * k, (cy - h * 0.1) * k, (cx + w * 0.13) * k, (cy + h * 1.5) * k],
                            radius=int(w * 0.10 * k), fill=(214, 120, 140, 255), outline=INK + (255,), width=lw)
    elif kind == 'laugh':
        d.ellipse([(cx - w * 0.38) * k, (cy - h * 1.5) * k, (cx + w * 0.38) * k, (cy + h * 1.2) * k],
                  fill=INK + (255,))


EXPR = [('00_neutral', 'oval', 'line'), ('01_happy', 'oval', 'smile'), ('02_surprised', 'oval', 'small'),
        ('03_sad', 'sad', 'frown'), ('04_angry', 'sad', 'frown'), ('05_silly', 'oval', 'tongue'),
        ('06_laughing', 'closed', 'laugh'), ('07_sleepy', 'closed', 'line'), ('08_crying', 'closed', 'open'),
        ('09_worried', 'oval', 'wavy')]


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
    # the ten expressions on the front head
    cv, box = views['front']
    W, H = cv.size
    hx0, hy0, hx1, hy1 = box
    hw, hh = hx1 - hx0, hy1 - hy0
    ew, eh = EYE['w'] * hw, EYE['h'] * hh
    lw = max(3, int(round(LW * hw)))
    for name, eye, mouth in EXPR:
        im = cv.copy()
        d = ImageDraw.Draw(im)
        for fx in EYE['x']:
            _eye(d, hx0 + fx * hw, hy0 + EYE['y'] * hh, ew, eh, eye, SS)
        _mouth(d, hx0 + 0.512 * hw, hy0 + MOUTH_Y * hh, 0.150 * hw, 0.034 * hh, mouth, SS, lw)
        if name == '08_crying':
            for fx in EYE['x']:
                d.ellipse([(hx0 + fx * hw - ew * 0.35) * SS, (hy0 + (EYE['y'] + 0.10) * hh) * SS,
                           (hx0 + fx * hw + ew * 0.35) * SS, (hy0 + (EYE['y'] + 0.16) * hh) * SS],
                          fill=(120, 180, 230, 255), outline=INK + (255,), width=max(2, lw // 2))
        im.resize((W // SS, H // SS), Image.LANCZOS).save(os.path.join(OUT, '%s.png' % name))
    readme = os.path.join(OUT, 'README.md')
    open(readme, 'w').write("""# heads/square/girl

Her head, built the same way as `heads/square/spiky/`: the bare square head from
`heads/square/head_3views-8f8a55d6.png`, her long brown hair traced from the character sheet she
sent, and the ten expressions.

- `front.png` `side.png` `back.png` — head with hair, no expression.
- `front.json` `side.json` `back.json` — `{"neck":[x,y]}`, the neck point in that canvas.
- `00_neutral` `01_happy` `02_surprised` `03_sad` `04_angry` `05_silly` `06_laughing` `07_sleepy`
  `08_crying` `09_worried` — the ten expressions, front only.
- Rebuild with `bodies/stickman/tools/qanaa_girl_head.py`.

Eye: a solid black oval (no white, no pupil, no separate brow). Sleep is a closed arc, sad a
slanted line. Mouths are the expression-sheet shapes restyled to the sheet's line weight.
""")
    print('wrote', OUT)


if __name__ == '__main__':
    main()
