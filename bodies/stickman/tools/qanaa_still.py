#!/usr/bin/env python3
"""One still of the girl, on the plate or on flat, for checking the composite against plate 04.

    python tools/qanaa_still.py --motion sit_floor --phase 0.5 --name seat_v1
    python tools/qanaa_still.py --stand --name stand_v1 --plain

Everything goes through the same compositor as the film (qanaa_20s.render_rgba: soft key, night
tint, TV rim) and the head layers in characters/slim/head. Writes to out/qanaa/<name>.png
and prints the measurements the plate is judged on: face box, floor contact, body extent.
"""
import os, sys, argparse, json
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qanaa_20s as Q
import os as _os
if _os.environ.get('QF_OUTFIT'):
    Q.PYJ = __import__('json').load(open(_os.environ['QF_OUTFIT']))
import qanaa_face as F
from stickman import pose, motion

OUT = os.path.join(Q.ROOT, 'out', 'qanaa')
PLATES = os.path.abspath(os.path.join(Q.ROOT, '..', '..', 'films', 'qanaa', 'plates', 'background_no_girl'))
FACE04 = (696, 378, 865, 588)          # plate px, 2048x1152
FLOOR04 = 1003                          # rug under her, plate px


def head_box(img, a):
    skin = ((img[..., 0] > 170) & (img[..., 1] > 80) & (img[..., 1] < 205) &
            (img[..., 2] < 130) & (a > 200)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(skin, connectivity=8)
    best = None
    for c in range(1, n):
        if st[c][4] < 4000:
            continue
        if best is None or st[c][4] > st[best][4]:
            best = c
    return None if best is None else tuple(st[best][:4])


def measure(img, a):
    hb = head_box(img, a)
    ys, xs = np.nonzero(a)
    return dict(face=None if hb is None else [int(v) for v in hb],
                sprite=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                feet=int(ys.max()))


def paste_like_plate(bg, img, al, plate='04', flip=True):
    """scale so her face box is the plate's face box (1:1), put her feet on the plate's floor line
    and her face centre on the drawn girl's face centre. Returns the numbers used."""
    hb = head_box(img, al)
    if hb is None:
        raise SystemExit('no face found in the sprite')
    hx, hy, hw, hh = hb
    ys, xs = np.nonzero(al)
    K = Q.W * Q.SS / 2048.0
    s = (FACE04[3] - FACE04[1]) * K / hh                  # face height 1:1 with the plate
    nw, nh = int(round(img.shape[1] * s)), int(round(img.shape[0] * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    al = cv2.resize(al, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    hx, hy, hw, hh = hx * s, hy * s, hw * s, hh * s
    if flip:
        img = img[:, ::-1].copy(); al = al[:, ::-1].copy(); hx = nw - (hx + hw)
    px = int(round((FACE04[0] + FACE04[2]) / 2.0 * K - (hx + hw / 2.0)))
    py = int(round(FLOOR04 * K - ys.max() * s))
    # contact shadow
    ys2, xs2 = np.nonzero(al)
    cx_, cy_ = px + (xs2.min() + xs2.max()) // 2, py + ys2.max()
    rx_, ry_ = int(0.42 * (xs2.max() - xs2.min())), max(6, int(0.045 * (ys2.max() - ys2.min())))
    bx0, bx1 = max(0, cx_ - rx_ - 40), min(bg.shape[1], cx_ + rx_ + 40)
    by0, by1 = max(0, cy_ - ry_ - 40), min(bg.shape[0], cy_ + ry_ + 40)
    sh = np.zeros((by1 - by0, bx1 - bx0), np.float32)
    cv2.ellipse(sh, (cx_ - bx0, cy_ - by0), (rx_, ry_), 0, 0, 360, 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 8 * Q.SS)
    roi = bg[by0:by1, bx0:bx1].astype(np.float32)
    bg[by0:by1, bx0:bx1] = np.clip(roi * (1 - 0.40 * sh[..., None]), 0, 255).astype(np.uint8)
    H_, W_ = img.shape[:2]
    x0, y0 = max(0, px), max(0, py); x1, y1 = min(bg.shape[1], px + W_), min(bg.shape[0], py + H_)
    sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
    a_ = (al[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
    roi = bg[y0:y1, x0:x1]
    bg[y0:y1, x0:x1] = (sub * a_ + roi * (1 - a_)).astype(np.uint8)
    return dict(scale=s, px=px, py=py, face=(hx, hy, hw, hh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--motion', default='sit_floor')
    ap.add_argument('--phase', type=float, default=0.5)
    ap.add_argument('--name', default='still')
    ap.add_argument('--plate', default='04')
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--stand', action='store_true')
    ap.add_argument('--mouth', default='closed')
    ap.add_argument('--no-face', action='store_true')
    ap.add_argument('--like-plate', action='store_true')
    ap.add_argument('--side-by-side', action='store_true')
    ap.add_argument('--legs', action='store_true', help='draw the seated leg mass over the engine legs')
    a = ap.parse_args()
    if not a.no_face and os.environ.get('QF_FACE_SHEET'):
        # off by default: the head comes from characters/slim/head (the square head cut). The old
        # expression-sheet layers in characters/slim/head_svg are only used when explicitly asked.
        F.apply()
    if a.stand:
        O = pose.standing('side')
    else:
        O = pose.at(motion.load(a.motion), 'side', a.phase)
    img, al = Q.render_rgba(O, a.mouth, tint=True)
    if a.legs:
        import qanaa_legs
        img, al = qanaa_legs.seated(img, al, O, Q.HPX * Q.SS, (img.shape[1] / 2.0, img.shape[0] * 0.88), Q.PYJ)
    m = measure(img, al)
    print(json.dumps(m))
    if a.plain:
        bg = np.full_like(img, 255)
        bg[..., 1] = np.where(al > 0, bg[..., 1], 0)
        cv2.imwrite(os.path.join(OUT, a.name + '.png'), np.dstack([img, al])[:, :, [2, 1, 0, 3]])
        return
    bg = Q.cover(os.path.join(PLATES, a.plate + '.webp'))
    if a.like_plate:
        print(json.dumps(paste_like_plate(bg, img, al, a.plate)))
    else:
        Q.stamp(bg, img, al, Q.X0, Q.GROUND)
    out = cv2.resize(bg, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, a.name + '.png'), out[:, :, ::-1])
    print('wrote', os.path.join(OUT, a.name + '.png'))
    if a.side_by_side:
        ref = cv2.imread(os.path.join(os.path.abspath(os.path.join(Q.ROOT, '..', '..', 'films', 'qanaa', 'plates', 'reference')), a.plate + '.webp'))
        ref = cv2.resize(ref, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)
        pair = np.vstack([ref, out])
        cv2.imwrite(os.path.join(OUT, a.name + '_vs_plate.png'), pair[:, :, ::-1])
        print('wrote', os.path.join(OUT, a.name + '_vs_plate.png'))


if __name__ == '__main__':
    main()
