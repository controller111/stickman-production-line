#!/usr/bin/env python3
"""Mount her head from the 4096 expression sheet onto the film's body.

The sheet is 6 cells by 12 rows on a grid measured from the ink. Four blocks of rows, two views:

    rows 1-4    front, large        rows 5-8    side, large
    rows 9-10   front, small        rows 11-12  side, small

The blocks are drawn at different sizes inside their cells and the heads sit at different places
in their cells, so neither the cell nor the ink box can be used to size or place a head. What is
stable inside a block is the face itself: the largest connected skin blob is the same width in
every cell of a block (front 330-332 px, side 249-251 px) while the ink box swings by 24% with the
ponytail. So the head is scaled by that blob and placed by its centre and its chin, which keeps
every expression the same size and in the same place on the body.

Nothing is written to disk: mount() hands back the art and the two numbers the engine's head
cache needs.
"""
import json
import os

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SHEET = '/downloads/Meta_AI_girl_expressions_mouths_transparent_4096_20261229_044510-68929029.png'
GRID = '/tmp/girl_grid_big.json'

PAD = 320
CANVAS = (459, 412)
CHIN_Y, FACE_CX = 400, 229.5
# width of the largest skin blob, in art px, that reproduces the proof Main approved
TARGET = {'front': 321.2, 'side': 209.0}
SIDE_PIVOT_PX = 40

BLOCKS = ((1, 4, 'front'), (5, 8, 'side'), (9, 10, 'front'), (11, 12, 'side'))

_sheet = {}
_grid = {}
_meas = {}


def sheet():
    if 'im' not in _sheet:
        Image.MAX_IMAGE_PIXELS = None
        _sheet['im'] = Image.open(SHEET).convert('RGBA')
    return _sheet['im']


def grid():
    if not _grid:
        _grid.update(json.load(open(GRID)))
    return _grid['x_edges'], _grid['y_edges']


def view_of_row(row):
    for a, b, v in BLOCKS:
        if a <= row <= b:
            return v
    raise ValueError('no block for row %d' % row)


def cell(row, col):
    xe, ye = grid()
    return sheet().crop((xe[col - 1], ye[row - 1], xe[col], ye[row]))


def measure(row, col):
    """-> dict(blob=(x0,y0,x1,y1), w, chin, cx) in sheet px, from the largest skin blob."""
    key = (row, col)
    if key in _meas:
        return _meas[key]
    a = np.asarray(cell(row, col)).astype(int)
    ink = a[..., 3] > 40
    skin = ((a[..., 0] > 170) & (a[..., 1] > 80) & (a[..., 1] < 200) & (a[..., 2] < 120) &
            ((a[..., 0] - a[..., 2]) > 80) & ink).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    if n <= 1:
        raise ValueError('no face in cell %d,%d' % (row, col))
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h, area = st[i]
    blob = (int(x), int(y), int(x + w - 1), int(y + h - 1))
    # the chin is the last row of the face that is still most of the face's width: a tongue or a
    # drop hanging below it is narrow and does not count
    rows = (lab[y:y + h, x:x + w] == i).sum(1)
    wide = np.nonzero(rows >= 0.5 * rows.max())[0]
    chin = int(y + wide.max())
    out = {'blob': blob, 'w': int(w), 'h': int(h), 'chin': chin,
           'cx': (blob[0] + blob[2]) / 2.0, 'area': int(area)}
    _meas[key] = out
    return out


_bw = {}


def block_width(row):
    """The width every head in this block is drawn at: the median blob width of its 24 cells, so
    one cell whose face is cut by a tear or a hand cannot resize a head."""
    for a, b, v in BLOCKS:
        if a <= row <= b:
            if a not in _bw:
                ws = sorted(measure(r, c)['w'] for r in range(a, b + 1) for c in range(1, 7))
                _bw[a] = ws[len(ws) // 2]
            return _bw[a]
    raise ValueError('no block for row %d' % row)


def clean(row, col):
    """The cell's art with everything not connected to her face dropped.

    Each cell holds her head, her own ponytail strand, and often a fragment of the row below whose
    ponytail reaches up into the cell. The fragment is a separate ink component that touches
    nothing of hers, so the head is kept as the face component plus every ink component that
    touches it, one ring at a time, and the rest is dropped."""
    im = cell(row, col)
    a = np.asarray(im).astype(np.uint8).copy()
    ink = a[..., 3] > 40
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    m = measure(row, col)
    fx, fy, fx1, fy1 = m['blob']
    inside = np.zeros_like(ink)
    inside[fy:fy1 + 1, fx:fx1 + 1] = True
    keep = set(int(v) for v in np.unique(lab[inside & ink]) if v)
    if not keep:
        raise ValueError('no ink under the face in cell %d,%d' % (row, col))
    for _ in range(3):
        mask = np.isin(lab, list(keep)).astype(np.uint8)
        d = cv2.dilate(mask, np.ones((13, 13), np.uint8))
        hit = set(int(v) for v in np.unique(lab[(d > 0) & ink]) if v) - keep
        if not hit:
            break
        keep |= hit
    # a strand of her own hair can sit a few px off the mass and is still hers; anything under
    # 200 px is a speck of the key edge or the neighbour's, and goes
    allc = set(int(v) for v in np.unique(lab[ink]) if v)
    big = set(v for v in keep if st[v][4] >= 200)
    dropped = len(set(v for v in allc - keep if st[v][4] >= 200))
    keep = big
    a[..., 3] = np.where(np.isin(lab, list(keep)), a[..., 3], 0)
    return Image.fromarray(a), dropped, int(n - 1)


def mount(row, col):
    """-> (art RGBA, (left, top) canvas shift, k) for a head at the film's head size."""
    view = view_of_row(row)
    m = measure(row, col)
    k = TARGET[view] / float(block_width(row))
    im, ndrop, ncomp = clean(row, col)
    im2 = im.resize((int(round(im.width * k)), int(round(im.height * k))), Image.LANCZOS)
    ox = int(round(FACE_CX - m['cx'] * k))
    oy = int(round(CHIN_Y - m['chin'] * k))
    left, top = min(0, ox), min(0, oy)
    right = max(CANVAS[0], ox + im2.width)
    bottom = max(CANVAS[1], oy + im2.height)
    out = Image.new('RGBA', (right - left, bottom - top), (0, 0, 0, 0))
    out.alpha_composite(im2, (ox - left, oy - top))
    # the resize can ring a few specks off the edge; anything under 200 art px that is not the
    # head is not hers either
    b = np.asarray(out).copy()
    inkb = b[..., 3] > 40
    nb, lb, sb, _ = cv2.connectedComponentsWithStats(inkb.astype(np.uint8), connectivity=8)
    if nb > 2:
        big = [i for i in range(1, nb) if sb[i][4] >= 200]
        b[..., 3] = np.where(np.isin(lb, big), b[..., 3], 0)
        out = Image.fromarray(b)
    out.info['dropped'] = ndrop
    out.info['components'] = ncomp
    return out, (left, top), k


def install(view, art, off, headlib):
    """Put the mounted head straight into the engine's layer cache, mouth and hair switched off."""
    cv = Image.new('RGBA', (art.width + 2 * PAD, art.height + 2 * PAD), (0, 0, 0, 0))
    cv.alpha_composite(art, (PAD, PAD))
    headlib._c[view + '_head'] = np.asarray(cv).astype(np.float32)
    headlib._c[view + '_hair'] = None
    for st in ('open', 'half', 'closed'):
        headlib._c['%s_mouth_%s' % (view, st)] = None
    c = headlib.CROP[view]
    shift = SIDE_PIVOT_PX if view == 'side' else 0
    headlib.CROP[view] = (c[0] - PAD + off[0] + shift, c[1] - PAD + off[1], c[2], c[3])


if __name__ == '__main__':
    for row in range(1, 13):
        v = view_of_row(row)
        ws = [measure(row, c)['w'] for c in range(1, 7)]
        ks = [TARGET[v] / w for w in ws]
        print('row %2d %-5s blob widths %s  k %.3f-%.3f' % (row, v, ws, min(ks), max(ks)))
