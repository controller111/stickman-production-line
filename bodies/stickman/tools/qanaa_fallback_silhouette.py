#!/usr/bin/env python3
"""The fallback that works whatever he decides about the face: his head on the body, his wig on,
and no face parts at all - no eyes, no brows, no mouth layers.

The mouth he drew on the front head is covered with the head's own orange so the head is bare.

    python tools/qanaa_fallback_silhouette.py -> out/qanaa/silhouette_{front,side}.png
"""
import os, sys, json, math
import numpy as np, cv2
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stickman import pose, draw, head as headlib, pose as P
from stickman.draw import SPEC

A = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head')
BARE = os.path.join(A, 'bare')
WIG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_ref')
OUT = os.path.join(ROOT, 'out', 'qanaa')
# view -> (cut in wig_ref, scale, offset in head px from the head's alpha-box top-left)
# side y: his figure arrived as -476.4, which lifts the hair a whole head above the skull; read as
# -47.64 it lands where the old side fit sat (-47.0), which is the anchor he checked against.
HAIR = {
    'front': ('front.png', 1.16, (-75.4, -79.0)),
    'side': ('wig_ref_side_hi.png', 0.5900, (-98.8, -47.64)),
}
DRAWN_MOUTH = (0.489, 0.727, 0.544, 0.757)
W, H, SS, HPX = 900, 1000, 2, 640


def bare_layers():
    os.makedirs(BARE, exist_ok=True)
    for view in ('front', 'side', 'back'):
        im = Image.open(os.path.join(A, view + '_head.png')).convert('RGBA')
        if view == 'front':
            a = np.array(im)
            ys, xs = np.where(a[..., 3] > 0)
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
            Wd, Hd = x1 - x0 + 1, y1 - y0 + 1
            col = tuple(a[int(y0 + 0.6 * Hd), int(x0 + 0.3 * Wd)][:3])
            px0, py0 = int(x0 + DRAWN_MOUTH[0] * Wd) - 3, int(y0 + DRAWN_MOUTH[1] * Hd) - 3
            px1, py1 = int(x0 + DRAWN_MOUTH[2] * Wd) + 3, int(y0 + DRAWN_MOUTH[3] * Hd) + 3
            a[py0:py1, px0:px1] = (*col, 255)
            im = Image.fromarray(a)
        im.save(os.path.join(BARE, view + '_head.png'))


def head_place(view, origin, hpx):
    """where head_item puts the head layer, in image pixels"""
    O = pose.standing(view)
    up = P.rot(O['torso']) @ np.array([0.0, 1.0])
    collar = O['pelvis'] + up * P.NECK_UP
    chin = collar + P.rot(O['head']) @ np.array([0.0, SPEC['chin_above_neck']])
    img, pivot, hp = headlib.compose(view, 'closed')
    k = hpx / hp
    a = math.radians(O['head'])
    Amat = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) * k
    target = np.array(origin, float) + chin * np.array([hpx, -hpx])
    tl = target - Amat @ np.array(pivot, float)
    return tl, k, img.shape[:2]


def render(view):
    bare_layers()
    headlib.DIR = BARE
    headlib._c.clear()
    img = np.full((H * SS, W * SS, 3), (232, 240, 248), np.uint8)
    origin = (W * SS / 2, (H - 40) * SS)
    draw.character(img, pose.standing(view), 'base', origin, HPX * SS, 'closed')
    tl, k, hshape = head_place(view, origin, HPX * SS)
    hair_file, hair_scale, hair_off = HAIR[view]
    hair = Image.open(os.path.join(WIG, hair_file)).convert('RGBA')
    # his front hair cut carries a second, detached piece - 93 px at (256,329), the little mouth
    # from his reference that came along with the cut. A no-face render keeps only the hair.
    if view == 'front':
        hb = np.array(hair)
        m = (hb[..., 3] > 128).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = 1 + int(np.argmax(st[1:, 4]))
        hb[..., 3] = np.where(lab == keep, hb[..., 3], 0)
        hair = Image.fromarray(hb)
    s = hair_scale * k
    hw, hh = int(round(hair.width * s)), int(round(hair.height * s))
    hair = hair.resize((hw, hh), Image.LANCZOS)
    hx = int(round(tl[0] + hair_off[0] * k)); hy = int(round(tl[1] + hair_off[1] * k))
    cv = Image.fromarray(img).convert('RGBA')
    cv.alpha_composite(hair, (hx, hy))
    out = np.array(cv.convert('RGB'))
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]


def main():
    os.makedirs(OUT, exist_ok=True)
    for view in ('front', 'side'):
        im = render(view)
        cv2.imwrite(os.path.join(OUT, 'silhouette_%s.png' % view), im)
        print(view, im.shape)


if __name__ == '__main__':
    main()
