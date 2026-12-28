#!/usr/bin/env python3
"""The ponytail wig on his adopted head - the reference fit, one cut and one scale per view.

Method, as established on the reference image: his reference is cut into RGBA hair pieces at the
reference's own resolution (films/qanaa/assets/wig_ref). The placement is measured in the reference
as the hair's left/right/top edges relative to the head's orange box and its chin line, then applied
to his new head.

Each cut carries its own scale, because a cut made from a bigger face needs a smaller number to land
at the same physical size on the same head. Front and back come from the 260 px face and sit at 1.16
with explicit offsets in head pixels from the head's alpha-box top-left. The side is a cut rebuilt
around the new head (hair_side_clean.png) at 0.68, placed by rule, not by pixels: its outer right
edge flush with the head's right edge, its top a tenth of its own height above the head's top.
tools/qanaa_hair.py owns the table and the rule.

    python tools/qanaa_wig_fit.py -> out/qanaa/wig_fit_{front,side,back}.png
"""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qanaa_hair

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WIG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_ref')
OUT = os.path.join(ROOT, 'out', 'qanaa')

HEAD = {'front': os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head', 'front_head.png'),
        'side':  os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head', 'side_head.png'),
        'back':  os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head', 'back_head.png')}

BG = (245, 245, 245)
PAD = 40


def head_bbox(im):
    ys, xs = np.where(np.array(im)[..., 3] > 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def mount(view):
    head = Image.open(HEAD[view]).convert('RGBA')
    hx0, hy0, hx1, hy1 = head_bbox(head)
    head = head.crop((hx0, hy0, hx1, hy1))
    hair, dx, dy, trimmed = qanaa_hair.fit(view, head.width, head.height)
    w, h = hair.size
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
        name, scale, off, _rim = qanaa_hair.HAIR[view]
        print('%-6s %s  %s scale %.4f  dx/dy rule %s' % (view, im.size, name, scale, off))


if __name__ == '__main__':
    main()
