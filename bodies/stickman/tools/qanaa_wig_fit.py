#!/usr/bin/env python3
"""The ponytail wig on his adopted head - the reference fit, one cut and one scale per view.

Method, as established on the reference image: his reference is cut into RGBA hair pieces at the
reference's own resolution (films/qanaa/assets/wig_ref). The placement is measured in the reference
as the hair's left/right/top edges relative to the head's orange box and its chin line, then applied
to his new head.

Each cut carries its own scale, because a cut made from a bigger face needs a smaller number to land
at the same physical size on the same head. Front and back come from the 260 px face and sit at
1.16; the side was re-cut from a 484 px face (wig_ref_side_hi.png) and sits at 0.5900.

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

# view -> (cut file in wig_ref, scale, offset in head px from the head's alpha-box top-left)
# side y: his figure arrived as -476.4, which lifts the hair a whole head above the skull; read as
# -47.64 it lands exactly where the old side fit sat (-47.0), which is the anchor he checked against.
HAIR = {
    'front': ('front.png', 1.16, (-75.4, -79.0)),
    'side': ('wig_ref_side_hi.png', 0.5900, (-98.8, -47.64)),
    'back': ('back.png', 1.16, (-1.2, -80.0)),
}
BG = (245, 245, 245)
PAD = 40


def head_bbox(im):
    ys, xs = np.where(np.array(im)[..., 3] > 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def mount(view):
    head = Image.open(HEAD[view]).convert('RGBA')
    hx0, hy0, hx1, hy1 = head_bbox(head)
    head = head.crop((hx0, hy0, hx1, hy1))
    name, scale, off = HAIR[view]
    hair = Image.open(os.path.join(WIG, name)).convert('RGBA')
    w, h = int(round(hair.width * scale)), int(round(hair.height * scale))
    hair = hair.resize((w, h), Image.LANCZOS)
    dx, dy = off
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
        name, scale, off = HAIR[view]
        print('%-6s %s  %s scale %.4f offset (%.1f, %.1f)' % (view, im.size, name, scale, *off))


if __name__ == '__main__':
    main()
