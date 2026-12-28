#!/usr/bin/env python3
"""His adopted head with his face layers on it and the ponytail wig on top - one still per view.

Two data files drive it, no positions here:
  - characters/slim/head/face_slots.json  the face layers, read through tools/qanaa_adopted_head.py
  - tools/qanaa_hair.py                   one cut per view, its own scale, and the placement rule

The side cut is rebuilt around the new head and placed by rule (right edge flush with the head's
right edge, top a tenth of the hair's height above the head's top), so it follows the head instead
of carrying a pixel offset that only holds for one head size.

    python tools/qanaa_head_hair.py -> out/qanaa/head_hair_{front,side,back}.png
"""
import os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qanaa_adopted_head as AH
import qanaa_hair

OUT = os.path.join(ROOT, 'out', 'qanaa')
BG = (245, 245, 245)
PAD = 900


def head_size(view):
    x0, y0, x1, y1 = AH.head_box(view)
    return x1 - x0, y1 - y0


def compose(view, mouth='open', hair=True):
    """head + face layers, then the hair over them, flattened on the studio grey.
    Returns (image, trimmed px)."""
    head = AH.mounted(view, mouth)
    x0, y0, x1, y1 = AH.head_box(view)
    W, H = x1 - x0, y1 - y0
    cv = Image.new('RGBA', (head.width + 2 * PAD, head.height + 2 * PAD), (0, 0, 0, 0))
    cv.alpha_composite(head, (PAD, PAD))
    trimmed = 0
    if hair:
        piece, dx, dy, trimmed = qanaa_hair.fit(view, W, H)
        cv.alpha_composite(piece, (PAD + x0 + int(round(dx)), PAD + y0 + int(round(dy))))
    bb = cv.getbbox()
    cv = cv.crop((bb[0] - 20, bb[1] - 20, bb[2] + 20, bb[3] + 20))
    return AH.on_bg(cv, BG), trimmed


def head_size(view):
    x0, y0, x1, y1 = AH.head_box(view)
    return x1 - x0, y1 - y0


def main():
    os.makedirs(OUT, exist_ok=True)
    for view in ('front', 'side', 'back'):
        im, trimmed = compose(view)
        im.save(os.path.join(OUT, 'head_hair_%s.png' % view))
        name, scale, off, _rim = qanaa_hair.HAIR[view]
        hair, dx, dy, _ = qanaa_hair.fit(view, *head_size(view))
        print('%-6s %s  %s scale %.4f  hair %dx%d  dx %.1f dy %.1f  rim trimmed %d px'
              % (view, im.size, name, scale, hair.width, hair.height, dx, dy, trimmed))


if __name__ == '__main__':
    main()
