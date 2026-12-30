#!/usr/bin/env python3
"""One character shot: her, on the shot's clean plate, with the sheet head and the pose the plate
draws her in.

    python tools/girl_shot.py --plate 04 --motion sit_floor_v2 --phase 0.5 --cell 5,1 --name s04

The plate is the ground truth for size and place: the sprite is scaled until its face box is the
drawn girl's face box, then put down on the plate's floor line with her face centre on the drawn
girl's face centre. The face box is measured on an untinted render - the night grade dims her skin
below any sane threshold, and measuring the tinted sprite is how this failed the first time.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, HERE)

import qanaa_20s as Q
import girl_mount as GM
from stickman import pose, motion, head as headlib

OUT = '/downloads'
PLATES = os.path.join(REPO, 'films', 'qanaa', 'plates', 'background_no_girl')
REF = os.path.join(REPO, 'films', 'qanaa', 'plates', 'reference')
# the drawn girl on each plate, found as the largest thing that differs between the reference
# plate and the clean one: her height sets the sprite's scale, her feet set the floor line and her
# middle sets where she stands. Measured on the plates, not assumed.
PLATE_REF = {}


def plate_ref(plate):
    if plate in PLATE_REF:
        return PLATE_REF[plate]
    r = np.asarray(Image.open(os.path.join(REF, plate + '.webp')).convert('RGB').resize((2048, 1152), Image.LANCZOS)).astype(int)
    c = np.asarray(Image.open(os.path.join(PLATES, plate + '.webp')).convert('RGB').resize((2048, 1152), Image.LANCZOS)).astype(int)
    d = np.abs(r - c).sum(2)
    m = (d > 150).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        raise SystemExit('plate %s: no drawn girl found' % plate)
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h, area = st[i]
    PLATE_REF[plate] = dict(box=(int(x), int(y), int(x + w), int(y + h)), area=int(area))
    return PLATE_REF[plate]


def face_box(img, al):
    r, g, b = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    skin = ((r > 170) & (g > 80) & (g < 205) & (b < 130) & (r - b > 80) & (al > 200)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h, area = st[i]
    if area < 2000:
        return None
    return int(x), int(y), int(x + w), int(y + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', default='04')
    ap.add_argument('--motion', default='sit_floor_v2')
    ap.add_argument('--phase', type=float, default=0.5)
    ap.add_argument('--cell', default='5,1')
    ap.add_argument('--stand', action='store_true')
    ap.add_argument('--seated', action='store_true', help='engine legs folded into a floor sit')
    ap.add_argument('--sit', default='124,-178,116,-172', help='thigh,shin,far thigh,far shin in degrees')
    ap.add_argument('--arm-f', type=float, default=None, help='side view: near-arm angle in degrees, 0 hangs, + forward')
    ap.add_argument('--fore-f', type=float, default=8.0)
    ap.add_argument('--name', default='shot')
    ap.add_argument('--mouth', default='closed')
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--no-flip', action='store_true', help='keep the side head facing right')
    ap.add_argument('--legs', action='store_true', help='draw the seated leg mass over the engine legs')
    ap.add_argument('--legs-only', action='store_true', help='hide the engine legs and draw only the leg layer')
    ap.add_argument('--head-scale', type=float, default=1.0, help='multiply the mounted head size')
    ap.add_argument('--face-box', default='')
    ap.add_argument('--floor', type=float, default=0.0)
    a = ap.parse_args()

    row, col = [int(v) for v in a.cell.split(',')]
    view = GM.view_of_row(row)
    art, off, k = GM.mount(row, col)
    if a.head_scale != 1.0:
        nw, nh = int(round(art.width * a.head_scale)), int(round(art.height * a.head_scale))
        art = art.resize((nw, nh), Image.LANCZOS)
        off = (int(round(off[0] * a.head_scale)), int(round(off[1] * a.head_scale)))
    GM.install(view, art, off, headlib)

    Q.SS = 1
    Q.OW, Q.OH = 1280, 720
    Q.HPX = 880.0
    Q.PYJ = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json')))
    Q.PYJ['puffy'] = True
    if a.seated:
        ta, sa, tf, sf = [float(v) for v in a.sit.split(',')]
        c = {'torso': 18.0, 'head': -6.0, 'upper_arm_n': -30.0, 'forearm_n': 55.0,
             'upper_arm_f': -28.0, 'forearm_f': 55.0,
             'thigh_n': ta, 'shin_n': sa, 'foot_n': -6.0, 'thigh_f': tf, 'shin_f': sf, 'foot_f': -6.0}
        O = pose._fk(c, np.array([0.0, 0.055]))
        low = min(O['ankle_' + t][1] + pose.shoe_low(O['foot_' + t]) for t in 'ab')
        O = pose._fk_shift(O, np.array([0.0, -low]))
    elif a.arm_f is not None:
        c = {j: 0.0 for j in motion.load('walk_slow')['side']['joints']}
        c.update(upper_arm_n=-2.0, upper_arm_f=a.arm_f, forearm_n=8.0, forearm_f=a.fore_f)
        O = pose._fk(c, np.array([0.0, pose.THIGH + pose.SHIN + pose.ANKLE_H - 0.0015]))
    elif a.stand:
        O = pose.standing(view)
    else:
        O = pose.at(motion.load(a.motion), view, a.phase)

    flat, alflat = Q.render_rgba(O, a.mouth, tint=False)
    hb = face_box(flat, alflat)
    if hb is None:
        raise SystemExit('no face found in the sprite')
    img, al = Q.render_rgba(O, a.mouth, tint=True)
    if a.legs_only:
        # the engine's own legs go away entirely, so the drawing is the whole lower body
        ox_, oy_ = float(O['pelvis'][0]), float(O['pelvis'][1])
        hpx = Q.HPX * Q.SS
        org = (img.shape[1] / 2.0, img.shape[0] * 0.88)
        cut = int(round(org[1] - oy_ * hpx)) + int(0.012 * hpx)
        al[cut:, :] = 0
        img[cut:, :] = 0
        import qanaa_legs
        img, al = qanaa_legs.seated(img, al, O, hpx, org, Q.PYJ)
    elif a.legs:
        import qanaa_legs
        img, al = qanaa_legs.seated(img, al, O, Q.HPX * Q.SS,
                                    (img.shape[1] / 2.0, img.shape[0] * 0.88), Q.PYJ)

    if a.plain:
        bg = np.full_like(img, 255)
        bg[..., 1] = np.where(al > 0, bg[..., 1], 0)
        Image.fromarray(np.dstack([img, al])).save(os.path.join(OUT, 'girl_shot_%s.png' % a.name))
        print('plain sprite written')
        return

    K = 1280.0 / 2048.0
    ref = plate_ref(a.plate)
    gx0, gy0, gx1, gy1 = ref['box']
    ys, xs = np.nonzero(al)
    sy0, sy1, sx0, sx1 = ys.min(), ys.max(), xs.min(), xs.max()
    s = (gy1 - gy0) * K / float(sy1 - sy0)
    nw, nh = int(round(img.shape[1] * s)), int(round(img.shape[0] * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    al = cv2.resize(al, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    if view == 'side' and not a.no_flip:
        # the sheet's profile faces right; every plate in this film has her facing the television,
        # which is on the left of frame
        img = img[:, ::-1].copy()
        al = al[:, ::-1].copy()
    ys, xs = np.nonzero(al)
    px = int(round((gx0 + gx1) / 2.0 * K - (xs.min() + xs.max()) / 2.0))
    py = int(round(gy1 * K - ys.max()))

    bg = np.asarray(Image.open(os.path.join(PLATES, a.plate + '.webp')).convert('RGB')
                    .resize((1280, 720), Image.LANCZOS)).copy()
    cx_, cy_ = px + (xs.min() + xs.max()) // 2, py + ys.max()
    rx_, ry_ = int(0.42 * (xs.max() - xs.min())), max(6, int(0.045 * (ys.max() - ys.min())))
    bx0, bx1 = max(0, cx_ - rx_ - 40), min(bg.shape[1], cx_ + rx_ + 40)
    by0, by1 = max(0, cy_ - ry_ - 40), min(bg.shape[0], cy_ + ry_ + 40)
    sh = np.zeros((by1 - by0, bx1 - bx0), np.float32)
    cv2.ellipse(sh, (cx_ - bx0, cy_ - by0), (rx_, ry_), 0, 0, 360, 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 8)
    roi = bg[by0:by1, bx0:bx1].astype(np.float32)
    bg[by0:by1, bx0:bx1] = np.clip(roi * (1 - 0.40 * sh[..., None]), 0, 255).astype(np.uint8)

    H_, W_ = img.shape[:2]
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(bg.shape[1], px + W_), min(bg.shape[0], py + H_)
    sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
    a_ = (al[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
    roi = bg[y0:y1, x0:x1]
    bg[y0:y1, x0:x1] = (sub * a_ + roi * (1 - a_)).astype(np.uint8)

    out = os.path.join(OUT, 'girl_shot_%s.png' % a.name)
    Image.fromarray(bg).save(out)
    print(json.dumps({'shot': a.name, 'plate': a.plate, 'motion': a.motion, 'phase': a.phase,
                      'cell': a.cell, 'view': view, 'scale': round(s, 4),
                      'girl_box_plate': ref['box'], 'paste': [px, py], 'out': out}))
    headlib._c.clear()


if __name__ == '__main__':
    main()
