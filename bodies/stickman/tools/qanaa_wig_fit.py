#!/usr/bin/env python3
"""The ponytail wig on his adopted head: one cut per view, fitted by proportion.

His wig is not redrawn and not re-cut. The three cuts in films/qanaa/assets/wig_cut
(front 187x217, side 209x242, back 147x199) are placed on his new head PNGs with a scale
and an offset per view, and the front's detached lock is placed as its own piece so it
joins the wing instead of floating below it.

    python tools/qanaa_wig_fit.py -> out/qanaa/wig_fit_{front,side,back}.png

Fitted against his own reference (the wig on the square head, three views): hair covers the
skull down to the ear tabs, the fringe meets the forehead at eye level, the ponytail leaves
the crown and falls below the jaw. Scale is per view because the new head is taller than the
square head the wig was drawn around.

No engine file is written and no engine file is read. The wig stays a variable layer.
"""
import os
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WIG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_cut')
OUT = os.path.join(ROOT, 'out', 'qanaa')

# his adopted head, cut by Main from the 4096x2304 source
HEAD = {'front': '/downloads/head_front-0a7fa885.png',
        'side': '/downloads/head_side-b30e38ad.png',
        'back': '/downloads/head_back-2f66b2e9.png'}

# kx, ky: scale of the cut.  dx, dy: top-left of the scaled cut on the head PNG.
FIT = {'front': dict(kx=2.85, ky=3.25, dx=-60, dy=-92, lock=(6, -34)),
       'side': dict(kx=2.32, ky=3.05, dx=-22, dy=-55),
       'back': dict(kx=2.95, ky=3.75, dx=15, dy=-125)}

BG = (245, 245, 245)
CANVAS = 1400
ORIGIN = 350


def pieces(view):
    """the cut, split into its cap and any detached locks (the front has one)"""
    a = np.array(Image.open(os.path.join(WIG, view + '.png')).convert('RGBA'))
    m = (a[..., 3] > 128).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    idx = sorted([i for i in range(1, n) if st[i, 4] > 200], key=lambda i: -st[i, 4])
    if len(idx) <= 1:
        return [(a, False)]
    cap = a.copy()
    cap[np.isin(lab, idx[1:])] = 0
    out = [(cap, False)]
    for i in idx[1:]:
        piece = np.zeros_like(a)
        sel = lab == i
        piece[sel] = a[sel]
        out.append((piece, True))
    return out


def mount(view):
    p = FIT[view]
    head = Image.open(HEAD[view]).convert('RGBA')
    cv = Image.new('RGBA', (CANVAS, CANVAS), (0, 0, 0, 0))
    cv.alpha_composite(head, (ORIGIN, ORIGIN))
    for piece, is_lock in pieces(view):
        w = max(1, int(round(piece.shape[1] * p['kx'])))
        h = max(1, int(round(piece.shape[0] * p['ky'])))
        big = Image.fromarray(piece).resize((w, h), Image.LANCZOS)
        x, y = ORIGIN + p['dx'], ORIGIN + p['dy']
        if is_lock and 'lock' in p:
            x += p['lock'][0]
            y += p['lock'][1]
        cv.alpha_composite(big, (x, y))
    bb = cv.getbbox()
    cv = cv.crop((bb[0] - 40, bb[1] - 40, bb[2] + 40, bb[3] + 40))
    bg = Image.new('RGBA', cv.size, BG + (255,))
    bg.alpha_composite(cv)
    return bg.convert('RGB')


def main():
    os.makedirs(OUT, exist_ok=True)
    for view in ('front', 'side', 'back'):
        im = mount(view)
        im.save(os.path.join(OUT, 'wig_fit_%s.png' % view))
        print('%-6s %s  hair %dx%d at (%d,%d)' % (view, im.size,
              int(round(Image.open(os.path.join(WIG, view + '.png')).width * FIT[view]['kx'])),
              int(round(Image.open(os.path.join(WIG, view + '.png')).height * FIT[view]['ky'])),
              FIT[view]['dx'], FIT[view]['dy']))


if __name__ == '__main__':
    main()
