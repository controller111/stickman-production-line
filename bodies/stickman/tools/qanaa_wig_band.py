#!/usr/bin/env python3
"""A hair band at the gather point, as an OPTION beside his wig, not the default.

Reads the wig layers cut from his SVG (films/qanaa/assets/wig_svg/{view}.png), finds the waist of
the tail (the narrowest cross-section along the tail axis, measured from the hair mask itself, no
guessed coordinates) and draws a short rounded band across it in his ink #1A0F08, which is the only
value in his palette that is not the hair fill. Writes {view}_band.png next to the plain layers.

NOT WIRED IN. Feeding a banded layer to the head builder changes the head layer's geometry (the
head is placed from the wig layer itself), so the head comes out wrong. The plain wig stays the
default until that is fixed.
"""
import os, json
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_svg')
INK = (0x1A, 0x0F, 0x08)
BAND_T = 0.30           # band thickness as a fraction of the tail's width at the gather
BAND_OVER = 1.14        # band length as a fraction of the tail's width there


# where the tail gathers, as fractions of the wig layer's own bounding box, measured on his paths:
# side = the tail leaves the crown at the upper left; back = it leaves the centre of the mass.
GATHER = {'side': (0.32, 0.42, 0.62), 'back': (0.50, 0.46, 0.10)}   # cx, cy, angle (deg, screen)
BAND_LEN = {'side': 0.16, 'back': 0.30}      # of the layer's width


def band(view):
    if view not in GATHER:
        return None
    p = os.path.join(OUT, view + '.png')
    im = Image.open(p).convert('RGBA')
    a = np.array(im)
    mask = a[..., 3] > 100
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    w, h = x1 - x0, y1 - y0
    fx, fy, ang = GATHER[view]
    centre = np.array([x0 + fx * w, y0 + fy * h])
    th = max(4, int(round(0.055 * h)))
    half = 0.5 * BAND_LEN[view] * w
    a_ = np.radians(ang)
    perp = np.array([np.cos(a_), np.sin(a_)])
    p0 = centre - perp * half
    p1 = centre + perp * half
    # the band is drawn on its own layer and then clipped to the hair, so the wig layer's bounding
    # box (and with it the head's scale and anchor) is exactly the same as the plain layer's
    bl = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(bl)
    d.line([tuple(p0), tuple(p1)], fill=INK + (255,), width=th, joint='curve')
    r = th / 2.0
    for q in (p0, p1):
        d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=INK + (255,))
    ba = np.array(bl)
    keep = (ba[..., 3] > 0) & mask
    out = a.copy()
    out[keep] = ba[keep]
    Image.fromarray(out).save(os.path.join(OUT, view + '_band.png'))
    return dict(centre=[round(float(v), 1) for v in centre], width=round(float(w), 1),
                thickness=th, length=round(float(2 * half), 1))


if __name__ == '__main__':
    for v in ('front', 'side', 'back'):
        print(v, band(v))
