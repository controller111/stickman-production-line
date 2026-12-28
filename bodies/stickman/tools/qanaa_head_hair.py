#!/usr/bin/env python3
"""His adopted head with his face layers on it and the ponytail wig on top - one still per view.

Two data files drive it, no positions here:
  - characters/slim/head/face_slots.json  the face layers, read through tools/qanaa_adopted_head.py
  - HAIR below                            one cut per view, its own scale and offset

Each hair cut is measured against the head's own alpha-box top-left, so the number stays right
whatever the cut's resolution is. The side cut is made from a larger face than the front and back
cuts, so its scale is a different number against the same head: the relationship is what matters.

    python tools/qanaa_head_hair.py -> out/qanaa/head_hair_{front,side,back}.png
"""
import os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qanaa_adopted_head as AH

WIG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_ref')
OUT = os.path.join(ROOT, 'out', 'qanaa')
BG = (245, 245, 245)
PAD = 620

# view -> (file in wig_ref, scale, offset in head pixels from the head's alpha-box top-left)
# side y: his figure arrived as -476.4, which lifts the hair a whole head above the skull; read as
# -47.64 it lands exactly where the old side fit sat (-47.0), which is the anchor he checked against.
HAIR = {
    'front': ('front.png', 1.16, (-75.4, -79.0)),
    'side': ('wig_ref_side_hi.png', 0.5900, (-98.8, -47.64)),
    'back': ('back.png', 1.16, (-1.2, -80.0)),
}


def hair_piece(view):
    name, scale, off = HAIR[view]
    hair = Image.open(os.path.join(WIG, name)).convert('RGBA')
    w, h = int(round(hair.width * scale)), int(round(hair.height * scale))
    return hair.resize((w, h), Image.LANCZOS), off


def compose(view, mouth='open', hair=True):
    """head + face layers, then the hair over them, flattened on the studio grey"""
    head = AH.mounted(view, mouth)
    x0, y0, x1, y1 = AH.head_box(view)
    cv = Image.new('RGBA', (head.width + 2 * PAD, head.height + 2 * PAD), (0, 0, 0, 0))
    cv.alpha_composite(head, (PAD, PAD))
    if hair:
        piece, off = hair_piece(view)
        cv.alpha_composite(piece, (PAD + x0 + int(round(off[0])), PAD + y0 + int(round(off[1]))))
    bb = cv.getbbox()
    cv = cv.crop((bb[0] - 20, bb[1] - 20, bb[2] + 20, bb[3] + 20))
    return AH.on_bg(cv, BG)


def main():
    os.makedirs(OUT, exist_ok=True)
    for view in ('front', 'side', 'back'):
        im = compose(view)
        im.save(os.path.join(OUT, 'head_hair_%s.png' % view))
        name, scale, off = HAIR[view]
        print('%-6s %s  %s scale %.4f offset (%.1f, %.1f)' % (view, im.size, name, scale, off[0], off[1]))


if __name__ == '__main__':
    main()
