#!/usr/bin/env python3
"""Mount one of his ready heads on the engine's body.

A head is named by expression, never by pixel coordinates. mount(expression, view, mouth,
blink) returns the head art the engine reads, on the canvas the installed head layer uses,
with the chin on the same pivot as the body's neck. A shot therefore lists expressions, and
changing an expression is one word.

His head sheet is flat art: one cell is a whole head. Nothing is cut out of it except the
white paper round it. The mouth is his own open cell and the blink is his own closed-eye
cell, swapped in as regions of the same drawing - nothing is painted.

    from om_mount import mount, EXPRESSIONS
    mount('angry', 'front')                  # his angry head, mouth shut
    mount('neutral', 'side', mouth='open')   # his side talking head
    mount('happy', 'front', blink=True)      # his happy head with the eyes shut
"""
import json
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHEET = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'source',
                     'old_man_expressions_18_front_side.png')
CELLS = json.load(open(os.path.join(HERE, 'old_man_cells.json')))

# his sheet: eighteen expressions, row 1 is the front view, row 2 the same eighteen in profile
EXPRESSIONS = {
    'neutral': 1,
    'happy': 2,
    'sad': 4,
    'angry': 5,
    'laugh': 7,
    'shock': 16,
    'surprise': 18,
    'tongue': 15,
}
TALK_CLOSED = 1          # his neutral head, mouth shut
TALK_OPEN = 3            # his neutral head, mouth open - the talking cell
# which cell of each view has the eyes shut, when the sheet has one at all. A sheet without a
# shut-eye cell gets no blink: mount says so instead of inventing one.
BLINK = {'front': 2, 'side': 2}

# the installed head layer's canvas, and where his chin and face centre go on it, so his head
# sits on the neck the way the engine's own head does
CANVAS = (459, 412)
CHIN_Y = 400
FACE_CX = 229.5
TARGET_W = 458.0         # his head as wide as the head the body was drawn for

_cell = {}
_face = {}
_eyes = {}


def has_blink(view):
    """True only when this sheet declares a shut-eye cell for the view"""
    return BLINK.get(view) is not None


def _refuse_svg(path):
    raise ValueError(
        'this sheet is a flat SVG (%s): its paths are grouped by colour, not by expression, so '
        'one head cannot be taken out of it. Hand the line a PNG of the sheet, one cell per '
        'expression, and it mounts.' % os.path.basename(str(path)))


def use_sheet(png, cells):
    """hand the line a different sheet: a PNG with one head per cell, and its cell grid.
    Nothing about the file is assumed - a transparent PNG or one on flat white, and heads that
    drift inside their cells, all mount, because every cell's head box is measured here."""
    global SHEET, CELLS
    if str(png).lower().endswith('.svg'):
        _refuse_svg(png)
    if not os.path.exists(str(png)):
        raise ValueError('no sheet at %s' % png)
    SHEET = str(png)
    CELLS = cells if isinstance(cells, list) else json.load(open(cells))
    _cell.clear()
    _face.clear()
    _eyes.clear()


def _cell_art(col, row):
    key = (col, row)
    if key in _cell:
        return _cell[key]
    box = [c for c in CELLS if c['col'] == col and c['row'] == row][0]['box']
    x, y, w, h = box
    if str(SHEET).lower().endswith('.svg'):
        _refuse_svg(SHEET)
    im = Image.open(SHEET).convert('RGBA').crop((x, y, x + w, y + h))
    a = np.array(im).astype(int)
    # only the paper round him goes: the white that reaches the edge of the cell. His moustache,
    # brows, hair tufts and eye whites are white too, and punching those out left holes that
    # showed the set through his face the moment he stood in the room instead of on white.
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
        if y > 0: stack.append((y - 1, x))
        if y + 1 < h: stack.append((y + 1, x))
        if x > 0: stack.append((y, x - 1))
        if x + 1 < w: stack.append((y, x + 1))
    # a sheet that arrives already transparent keeps its own alpha; a sheet on flat white paper
    # has the paper taken off. The stored sheet is only ever read, never written.
    a[..., 3] = np.where(paper, 0, a[..., 3])
    _cell[key] = a.astype(np.uint8)
    return _cell[key]


def _face_box(col, row):
    key = (col, row)
    if key in _face:
        return _face[key]
    a = _cell_art(col, row).astype(int)
    skin = ((a[..., 0] > 170) & (a[..., 1] > 90) & (a[..., 1] < 205) &
            (a[..., 2] < 125) & ((a[..., 0] - a[..., 2]) > 90))
    ys, xs = np.where(skin)
    _face[key] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return _face[key]


def _eye_rect(col, row):
    """the band of the face that holds both lenses and both eyes, as a fraction of the face
    box, measured once on his neutral head: the dark rim of the glasses runs from 0.38 to 0.69
    of the face height. Every cell of one view is the same drawing, so the band is the same
    band on all of them and the closed-eye cell's eyes land exactly on the open cell's."""
    x0, y0, x1, y1 = _face_box(col, row)
    fw, fh = x1 - x0 + 1, y1 - y0 + 1
    return (x0 + int(0.03 * fw), y0 + int(0.36 * fh),
            x1 - int(0.03 * fw), y0 + int(0.71 * fh))


def mount(expr, view, mouth='closed', blink=False):
    """his head for this expression and view, mouth shut or open, eyes open or blinking"""
    row = 1 if view == 'front' else 2
    col = TALK_OPEN if mouth == 'open' else EXPRESSIONS[expr]
    a = _cell_art(col, row).copy()
    if blink:
        if not has_blink(view):
            raise ValueError(
                'this sheet has no shut-eye cell for the %s view, so there is no blink to make. '
                'Send a sheet with a closed-eyes cell and it blinks.' % view)
        src = _cell_art(BLINK[view], row)
        ex0, ey0, ex1, ey1 = _eye_rect(BLINK[view], row)
        tx0, ty0, tx1, ty1 = _eye_rect(col, row)
        # the two cells are the same drawing at different places on the sheet: carry the eyes
        # across face-relative, so the glasses land on the glasses
        sx0, sy0, sx1, sy1 = _face_box(BLINK[view], row)
        tx_, ty_, tx1_, ty1_ = _face_box(col, row)
        rw, rh = ex1 - ex0, ey1 - ey0
        dst = (tx0, ty0, tx0 + rw, ty0 + rh)
        srcr = (ex0, ey0, ex0 + rw, ey0 + rh)
        patch = src[srcr[1]:srcr[3], srcr[0]:srcr[2]]
        keep = a[dst[1]:dst[3], dst[0]:dst[2]]
        if patch.shape == keep.shape and patch.size:
            a[dst[1]:dst[3], dst[0]:dst[2]] = patch
    im = Image.fromarray(a)
    x0, y0, x1, y1 = _face_box(col, row)
    k = TARGET_W / float(im.width)
    im = im.resize((int(round(im.width * k)), int(round(im.height * k))), Image.LANCZOS)
    out = Image.new('RGBA', CANVAS, (0, 0, 0, 0))
    px = int(round(FACE_CX - ((x0 + x1) / 2.0) * k))
    py = int(round(CHIN_Y - y1 * k))
    out.alpha_composite(im, (px, py))
    return out
