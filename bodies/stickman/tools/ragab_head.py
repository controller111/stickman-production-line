#!/usr/bin/env python3
"""Cut Am Ragab's head set out of the sheet he sent, on the canvas the engine draws a head on.

    python tools/ragab_head.py [--out characters/slim/head/ragab]

His sheet is flat art: eighteen expressions in a row for the front view, the same eighteen in
profile under them. Every cell is the same drawing with a different face, so one cell per view is
enough to line the rest up - and every layer written here is his own pixels, placed, never redrawn.

What comes out, per view: one layer per expression, on the head canvas, with the chin on the same
pivot as the body's neck, and ragab_head.json, which is what head.py reads to draw him. The mouth
and the eyes are cut out of these layers afterwards, the same way Yassin's rig is cut out of his
set: tools/yassin_face_rig.py --set ragab.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHEET = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'source',
                     'old_man_expressions_18_front_side.png')
CELLS = os.path.join(HERE, 'old_man_cells.json')

# the eighteen columns, in the order they sit on the sheet. Named the way Yassin's set is named,
# so a shot asks for the same words whichever character is on screen.
NAMES = ['talk_neutral', 'happy', 'talk_open', 'sad', 'angry', 'talk_happy_open', 'laugh',
         'smirk', 'crying', 'talk_o_mouth', 'talk_smile', 'love_heart_eyes', 'dizzy_spiral',
         'tired', 'tongue_out', 'scream', 'embarrassed_blush', 'surprised_small']

# the canvas a head is drawn on: the engine's own head layer size, its chin pivot and the width the
# body was drawn for. Taken from tools/om_mount.py, which is how he has been mounted until now.
CANVAS = (459, 412)
CHIN_Y = 400
FACE_CX = 229.5
TARGET_W = 458.0
# his head as tall as Yassin's (0.2968 H above the chin), so the two of them read as one cast. His
# head is wider than the boy's, because his head is drawn square - that is his drawing, not a fit.
HEAD_H = 0.2968


def paper_off(a):
    """only the white paper that reaches the edge of the cell: his moustache, brows, hair and the
    whites of his eyes are white too, and punching those out leaves holes in his face."""
    white = (a[..., 0] > 235) & (a[..., 1] > 235) & (a[..., 2] > 235)
    paper = np.zeros_like(white)
    h, w = white.shape
    stack = [(y, x) for y in range(h) for x in (0, w - 1) if white[y, x]]
    stack += [(y, x) for x in range(w) for y in (0, h - 1) if white[y, x]]
    while stack:
        y, x = stack.pop()
        if paper[y, x] or not white[y, x]:
            continue
        paper[y, x] = True
        if y > 0:
            stack.append((y - 1, x))
        if y + 1 < h:
            stack.append((y + 1, x))
        if x > 0:
            stack.append((y, x - 1))
        if x + 1 < w:
            stack.append((y, x + 1))
    a[..., 3] = np.where(paper, 0, a[..., 3])
    return a


def face_box(a):
    skin = ((a[..., 0] > 170) & (a[..., 1] > 90) & (a[..., 1] < 205) &
            (a[..., 2] < 125) & ((a[..., 0] - a[..., 2]) > 90) & (a[..., 3] > 8))
    ys, xs = np.nonzero(skin)
    if len(ys) == 0:
        raise SystemExit('no face found in a cell')
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def cell(sheet, cells, col, row):
    box = [c for c in cells if c['col'] == col and c['row'] == row][0]['box']
    x, y, w, h = box
    return np.array(sheet.crop((x, y, x + w, y + h)).convert('RGBA')).astype(np.uint8)


def place(a):
    """his cell on the head canvas, scaled to the width the body was drawn for, chin on the pivot"""
    x0, y0, x1, y1 = face_box(a)
    k = TARGET_W / float(a.shape[1])
    im = Image.fromarray(a).resize(
        (int(round(a.shape[1] * k)), int(round(a.shape[0] * k))), Image.LANCZOS)
    out = Image.new('RGBA', CANVAS, (0, 0, 0, 0))
    px = int(round(FACE_CX - ((x0 + x1) / 2.0) * k))
    py = int(round(CHIN_Y - y1 * k))
    out.alpha_composite(im, (px, py))
    return np.array(out)


def measure(a, view):
    """what head.py needs: where the art starts and ends, the eye line, the brow, the half width"""
    al = a[..., 3] > 8
    ys, xs = np.nonzero(al)
    top, bottom = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    art_h = CHIN_Y - top
    px_per_h = art_h / HEAD_H
    orange = ((a[..., 0] > 170) & (a[..., 1] > 90) & (a[..., 1] < 205) &
              (a[..., 2] < 125) & ((a[..., 0] - a[..., 2]) > 90) & al)
    oys, oxs = np.nonzero(orange)
    face_half = (oxs.max() - oxs.min() + 1) / 2.0
    # the eye line: the darkest ink in the upper half of the face - his eyes and the rim of his
    # glasses sit on it, and it is what a hat or a gaze is measured against
    ink = (a[..., :3].max(2) < 90) & al
    band = ink.copy()
    band[:int(oys.min() + 0.25 * (oys.max() - oys.min())), :] = False
    band[int(oys.min() + 0.75 * (oys.max() - oys.min())):, :] = False
    iys, _ = np.nonzero(band)
    eye_y = float(np.median(iys)) if len(iys) else float(oys.min() + 0.4 * (oys.max() - oys.min()))
    return dict(
        pivot=[FACE_CX, float(CHIN_Y)],
        px_per_h=px_per_h,
        head_box=[x0, top, x1, bottom],
        eye=(CHIN_Y - eye_y) / px_per_h,
        brow=(CHIN_Y - eye_y) / px_per_h,
        top=(CHIN_Y - top) / px_per_h,
        half_w=(x1 - x0 + 1) / 2.0 / px_per_h,
        face_half=face_half / px_per_h,
        over_hair=False,
        box0=[0, 0],
    )


def build(out):
    os.makedirs(out, exist_ok=True)
    sheet = Image.open(SHEET)
    cells = json.load(open(CELLS))
    info = {'box': [0, 0, CANVAS[0], CANVAS[1]], 'views': {}, 'expr': {}}
    for view, row in (('front', 1), ('side', 2)):
        names = []
        for i, name in enumerate(NAMES):
            col = i + 1
            a = paper_off(cell(sheet, cells, col, row))
            placed = place(a)
            Image.fromarray(placed).save(os.path.join(out, '%s_%s.png' % (view, name)))
            names.append(name)
        ref = np.array(Image.open(os.path.join(out, '%s_talk_neutral.png' % view)))
        info['views'][view] = measure(ref, view)
        info['expr'][view] = names
        print('%s: %d layers, head %.3f H tall, px_per_h %.1f' % (
            view, len(names), info['views'][view]['top'], info['views'][view]['px_per_h']))
    with open(os.path.join(out, 'ragab_head.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print('wrote', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'characters', 'slim', 'head', 'ragab'))
    a = ap.parse_args()
    build(a.out)
