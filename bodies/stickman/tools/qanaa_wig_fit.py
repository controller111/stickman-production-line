#!/usr/bin/env python3
"""The ponytail wig on his adopted head - the reference fit, one uniform scale for all three views.

Method, as established on the reference image: his reference is cut into three RGBA hair pieces at
the reference's own resolution (films/qanaa/assets/wig_ref). The placement is measured in the
reference as the hair's left/right/top edges relative to the head's orange box and its chin line,
then applied to his new head at one uniform scale of 1.16 for all three views. No per-view scale.

Offsets are in head pixels from the head PNG's own alpha-box top-left.

    python tools/qanaa_wig_fit.py -> out/qanaa/wig_fit_{front,side,back}.png
"""
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WIG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_ref')
OUT = os.path.join(ROOT, 'out', 'qanaa')

HEAD = {'front': os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head', 'front_head.png'),
        'side':  os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head', 'side_head.png'),
        'back':  os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head', 'back_head.png')}

SCALE = 1.16
OFFSET = {'front': (-75.4, -79.0), 'side': (-124.1, -47.0), 'back': (-1.2, -80.0)}
BG = (245, 245, 245)
PAD = 40


def head_bbox(im):
    ys, xs = np.where(np.array(im)[..., 3] > 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def mount(view):
    head = Image.open(HEAD[view]).convert('RGBA')
    hx0, hy0, hx1, hy1 = head_bbox(head)
    head = head.crop((hx0, hy0, hx1, hy1))
    hair = Image.open(os.path.join(WIG, view + '.png')).convert('RGBA')
    w, h = int(round(hair.width * SCALE)), int(round(hair.height * SCALE))
    hair = hair.resize((w, h), Image.LANCZOS)
    dx, dy = OFFSET[view]
    ox, oy = int(round(dx)), int(round(dy))
    cv = Image.new('RGBA', (max(0, ox) + max(head.width, w) + 2 * PAD, max(0, oy) + max(head.height, h) + 2 * PAD), (0, 0, 0, 0))
    cv.alpha_composite(head, (PAD + max(0, -ox), PAD + max(0, -oy)))
    cv.alpha_composite(hair, (PAD + max(0, ox), PAD + max(0, oy)))
    bb = cv.getbbox()
    cv = cv.crop((bb[0] - PAD, bb[1] - PAD, bb[2] + PAD, bb[3] + PAD))
    bg = Image.new('RGBA', cv.size, BG + (255,))
    bg.alpha_composite(cv)
    return bg.convert('RGB')


def main():
    os.makedirs(OUT, exist_ok=True)
    for view in ('front', 'side', 'back'):
        im = mount(view)
        im.save(os.path.join(OUT, 'wig_fit_%s.png' % view))
        print('%-6s %s  scale %.2f offset (%.1f, %.1f)' % (view, im.size, SCALE, *OFFSET[view]))


if __name__ == '__main__':
    main()
