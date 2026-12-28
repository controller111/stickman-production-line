#!/usr/bin/env python3
"""The ponytail wig on his adopted head, fitted view by view.

His wig is not redrawn and not re-cut. Each view's cut from films/qanaa/assets/wig_cut is
scaled and placed on his new head PNG; the front's detached lock is a separate piece placed
behind the cap so its straight top edge is covered by the wing.

    python tools/qanaa_wig_fit.py -> out/qanaa/wig_fit_{front,side,back}.png

Fitted against his own reference (the wig on the square head, three views). The new head is
taller than the square head the wig was drawn around, so the scale is per view; the rule
applied is the one in the reference - hair covers the skull down to the ear tabs and its edge
runs just outside the head's own outline, the fringe meets the forehead at brow level, the
ponytail leaves the crown and falls below the jaw.

Offsets are the top-left of the cut's bounding box on the head PNG, in head pixels.
No engine file is written and no engine file is read. The wig stays a variable layer.
"""
import os
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WIG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_cut')
OUT = os.path.join(ROOT, 'out', 'qanaa')

HEAD = {'front': '/downloads/head_front-0a7fa885.png',
        'side': '/downloads/head_side-b30e38ad.png',
        'back': '/downloads/head_back-2f66b2e9.png'}

# kind -> (kx, ky, x, y).  'cap' is the piece over the skull, 'lock' the front's loose lock.
FIT = {'front': [('lock', 2.85, 3.25, -43, 217), ('cap', 2.85, 3.25, 37, -92)],
       'side':  [('cap', 1.97, 2.59, -6, -45)],
       'back':  [('cap', 2.55, 3.20, 25, -140)]}

# drawing order: the front's lock goes under the head and under the cap, so the wing hides its cut
ORDER = {'front': ['lock', 'head', 'cap'], 'side': ['head', 'cap'], 'back': ['head', 'cap']}

BG = (245, 245, 245)
CANVAS, ORIGIN = 1800, 650


def bbox(m):
    ys, xs = np.where(m)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def parts(view):
    """the cut split into its pieces: cap, plus the front's detached lock"""
    a = np.array(Image.open(os.path.join(WIG, view + '.png')).convert('RGBA'))
    m = a[..., 3] > 128
    if view != 'front':
        return {'cap': m}
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    idx = sorted([i for i in range(1, n) if st[i, 4] > 200], key=lambda i: -st[i, 4])
    cap = m.copy()
    cap[np.isin(lab, idx[1:])] = False
    return {'cap': cap, 'lock': np.isin(lab, idx[1:])}


def mount(view):
    masks = parts(view)
    head = Image.open(HEAD[view]).convert('RGBA')
    cv = Image.new('RGBA', (CANVAS, CANVAS), (0, 0, 0, 0))
    for kind in ORDER[view]:
        if kind == 'head':
            cv.alpha_composite(head, (ORIGIN, ORIGIN))
            continue
        _, kx, ky, x, y = [s for s in FIT[view] if s[0] == kind][0]
        m = masks[kind]
        x0, y0, x1, y1 = bbox(m)
        sub = m[y0:y1 + 1, x0:x1 + 1]
        w = max(1, int(round((x1 - x0 + 1) * kx)))
        h = max(1, int(round((y1 - y0 + 1) * ky)))
        big = cv2.resize(sub.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        piece = np.zeros((h, w, 4), np.uint8)
        src = np.array(Image.open(os.path.join(WIG, view + '.png')).convert('RGBA'))[y0:y1 + 1, x0:x1 + 1]
        src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LANCZOS4)
        src[~big] = 0
        cv.alpha_composite(Image.fromarray(src), (ORIGIN + x, ORIGIN + y))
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
        print('%-6s %s  %s' % (view, im.size, FIT[view]))


if __name__ == '__main__':
    main()
