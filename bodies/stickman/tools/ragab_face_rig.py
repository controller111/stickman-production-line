#!/usr/bin/env python3
"""Cut a mouth and eye rig for Am Ragab out of his own layers, in the format head.py already reads.

    python tools/ragab_face_rig.py [--build]

This is a second rig, not a second way of doing things: it writes the same rig.json, the same
base_<view>.png and the same eye_*/mouth_* patches into characters/slim/head/ragab/rig, so
head.rig_compose draws him without knowing which character it has. It is separate from
tools/yassin_face_rig.py because his face is a different problem to measure: his eyes are two
small dots inside round glasses rather than a big oval, and his mouth sits under a white
moustache that is bigger than the mouth itself, so a search for "the biggest thing in the lower
face" finds the moustache. Here the eye is the dark dot, and every mouth is found by what
changes between his neutral head and the head that says that shape.

Nothing is invented: every eye and every mouth here is pixels he drew. The rig only places them.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SET = os.path.join(ROOT, 'characters', 'slim', 'head', 'ragab')
RIG = os.path.join(SET, 'rig')
VIEWS = ('front', 'side')

# what each mouth shape is cut from: his own cells. The profile keeps his own mouth, the way the
# boy's profile does, because the mouth sits so close to the jaw line that a patch shows the edge.
# Three shapes, and they are the three his sheet gives cleanly: a resting line, an open mouth and
# a round one. The expressive cells (laugh, scream) redraw the moustache and the cheeks around the
# mouth, and a patch of that carries its own edge; they stay whole-head expressions instead.
MOUTHS = {
    'closed': 'talk_neutral',
    'open': 'talk_open',
}
EYES = {'open': 'talk_neutral'}
MOUTH_READY = {'front': True, 'side': False}
READY = {'front': True, 'side': True}
LID_ANCHOR = 0.60        # the closed line sits inside the lens, a little above its middle


def load(name, view):
    p = os.path.join(SET, '%s_%s.png' % (view, name))
    if not os.path.exists(p):
        raise SystemExit('missing layer: %s' % p)
    return np.asarray(Image.open(p).convert('RGBA')).astype(np.int16)


def face_box(a):
    al = a[..., 3] > 8
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    orange = (r > 170) & (g > 90) & (g < 205) & (b < 125) & ((r - b) > 90) & al
    ys, xs = np.nonzero(orange)
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def dark_blobs(a, min_area=40):
    """the ink in his face: his pupils, his mouth, his wrinkles and the rim of his glasses"""
    al = a[..., 3] > 8
    dark = ((a[..., :3].max(2) < 110) & al).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(dark, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area >= min_area:
            out.append(dict(area=int(area), x=int(x), y=int(y), w=int(w), h=int(h),
                            cx=float(ce[i][0]), cy=float(ce[i][1])))
    return out


def find_eyes(a, view):
    """his pupil: a dark dot in the upper half of the face. In profile there is one."""
    fx0, fx1, fy0, fy1 = face_box(a)
    fh = fy1 - fy0
    cand = [b for b in dark_blobs(a) if 300 < b['area'] < 1400
            and 8 <= b['w'] <= 34 and 20 <= b['h'] <= 70
            and fy0 + 0.35 * fh < b['cy'] < fy0 + 0.75 * fh]
    cand.sort(key=lambda b: b['cx'])
    if view == 'front':
        if len(cand) < 2:
            raise SystemExit('front: could not find two pupils: %s' % cand)
        return cand[:2]
    if not cand:
        raise SystemExit('side: could not find the pupil')
    return cand[-1:]


def find_mouth(a, view, ref=None):
    """the mouth: the widest dark thing in the bottom of his face. In the front view his resting
    mouth is a long line under the moustache; the moustache itself is white, so it is not ink."""
    fx0, fx1, fy0, fy1 = face_box(a)
    fh, fw = fy1 - fy0, fx1 - fx0
    cand = [b for b in dark_blobs(a, 25) if b['cy'] > fy0 + 0.72 * fh and b['w'] < 0.75 * fw]
    if not cand:
        raise SystemExit('no mouth found in the %s view' % view)
    best = max(cand, key=lambda b: b['w'])
    group = [b for b in cand if abs(b['cy'] - best['cy']) < 26 and b['area'] > 0.25 * best['area']]
    x0 = min(b['x'] for b in group); y0 = min(b['y'] for b in group)
    x1 = max(b['x'] + b['w'] for b in group); y1 = max(b['y'] + b['h'] for b in group)
    return dict(x=x0, y=y0, w=x1 - x0, h=y1 - y0, cx=(x0 + x1) / 2.0, cy=(y0 + y1) / 2.0)


def build_base(a, eyes, mouth):
    """his head with the eyes and the mouth taken out, filled from the skin that surrounds them -
    inside his glasses that is the lens, so the fill stays his"""
    out = a[..., :3].astype(np.uint8).copy()
    pad = 6
    boxes = [(e['x'] - pad, e['y'] - pad, e['x'] + e['w'] + pad, e['y'] + e['h'] + pad)
             for e in eyes]
    if mouth is not None:
        boxes.append((mouth['x'] - pad, mouth['y'] - pad,
                      mouth['x'] + mouth['w'] + pad, mouth['y'] + mouth['h'] + pad))
    for x0, y0, x1, y1 in boxes:
        x0 = max(0, x0); y0 = max(0, y0); x1 = min(out.shape[1], x1); y1 = min(out.shape[0], y1)
        m = np.zeros(out.shape[:2], np.uint8)
        m[y0:y1, x0:x1] = 255
        out = cv2.inpaint(out, m, 4, cv2.INPAINT_TELEA)
    return np.dstack([out, a[..., 3].astype(np.uint8)])


def ink_patch(a, box, pad=4, largest=False):
    """only his ink, with a soft edge, and the pixels it sits on: the skin round it is not carried,
    so the patch cannot leave a seam on a face that is one flat orange."""
    x0, y0, x1, y1 = box
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(a.shape[1], x1 + pad); y1 = min(a.shape[0], y1 + pad)
    sub = a[y0:y1, x0:x1]
    al = sub[..., 3] > 8
    ink = ((sub[..., :3].max(2) < 150) & al).astype(np.uint8)
    if largest:
        # only the mouth itself: his cells carry a crease under the mouth that his neutral head
        # does not, and it would come across as a second line under his lip
        n, lab, st, ce = cv2.connectedComponentsWithStats(ink, 8)
        if n > 1:
            ink = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur((ink * 255).astype(np.uint8), (0, 0), 1.2)
    alpha = np.where(al, alpha, 0)
    out = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    out[..., :3] = np.clip(sub[..., :3], 0, 255)
    out[..., 3] = alpha
    return out, (x0, y0)


def lid_down(patch, k, anchor=1.0):
    """the eye with the lid part way down: a flatter oval of his own ink, on a mask of its own so
    the shape never has to be read back out of a colour that is nearly black"""
    a = patch[..., 3]
    ys, xs = np.nonzero(a > 128)
    if len(ys) == 0:
        return patch
    y0, y1 = ys.min(), ys.max(); x0, x1 = xs.min(), xs.max()
    ink = patch[..., :3][a > 128]
    col = ink[np.argmin(ink.sum(1))] if len(ink) else np.array([20, 16, 18])
    h, w = patch.shape[:2]
    ww = max(3.0, (x1 - x0 + 1) * 0.92)
    hh = max(4.0, (y1 - y0 + 1) * k)
    cx = (x0 + x1) / 2.0
    cy = y0 + (y1 - y0 + 1) * anchor - hh / 2.0
    big = 8
    mask = np.zeros((h * big, w * big), np.uint8)
    cv2.ellipse(mask, (int(round(cx * big)), int(round(cy * big))),
                (max(1, int(round(ww / 2 * big))), max(1, int(round(hh / 2 * big)))),
                0, 0, 360, 255, -1, cv2.LINE_AA)
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    out = np.zeros_like(patch)
    out[..., :3] = col
    out[..., 3] = m
    return out


def build(verbose=True):
    os.makedirs(RIG, exist_ok=True)
    info = {'views': {}, 'mouths': MOUTHS, 'eyes': EYES, 'ready': dict(READY)}
    for view in VIEWS:
        ref = load('talk_neutral', view)
        eyes = find_eyes(ref, view)
        mouth = None
        if MOUTH_READY[view]:
            try:
                mouth = find_mouth(ref, view)
            except SystemExit:
                mouth = None
        base = build_base(ref, eyes, mouth)
        Image.fromarray(base).save(os.path.join(RIG, 'base_%s.png' % view))
        eyes_only = build_base(ref, eyes, None)
        Image.fromarray(eyes_only).save(os.path.join(RIG, 'base_mouth_%s.png' % view))
        v = {'eyes': [dict(x=e['x'], y=e['y'], w=e['w'], h=e['h']) for e in eyes],
             'mouth': dict(x=mouth['x'], y=mouth['y'], w=mouth['w'], h=mouth['h']) if mouth
             else dict(x=0, y=0, w=0, h=0),
             'mouth_ready': bool(MOUTH_READY[view]),
             'patches': {}}
        if verbose:
            print('%s: eyes %s  mouth %s' % (
                view, [(e['x'], e['y'], e['w'], e['h']) for e in eyes],
                (mouth['x'], mouth['y'], mouth['w'], mouth['h']) if mouth else None))
        # the eye: his own dot, and the lids made from it
        for i, e in enumerate(eyes):
            patch, at = ink_patch(ref, (e['x'], e['y'], e['x'] + e['w'], e['y'] + e['h']))
            name = 'eye_open_%s_%d.png' % (view, i)
            Image.fromarray(patch).save(os.path.join(RIG, name))
            v['patches'][name] = dict(x=at[0], y=at[1])
            for tag, k in (('half', 0.55), ('quarter', 0.28), ('closed', 0.15)):
                n2 = 'eye_%s_%s_%d.png' % (tag, view, i)
                Image.fromarray(lid_down(patch, k, anchor=LID_ANCHOR)).save(
                    os.path.join(RIG, n2))
                v['patches'][n2] = dict(x=at[0], y=at[1])
        # the mouths, each found by what changes against his neutral head
        if MOUTH_READY[view]:
            for shape, layer in MOUTHS.items():
                a = load(layer, view)
                if shape == 'closed':
                    box = (mouth['x'], mouth['y'], mouth['x'] + mouth['w'],
                           mouth['y'] + mouth['h'])
                    patch, at = ink_patch(a, box)
                else:
                    box = mouth_change_box(a, ref, mouth)
                    patch, at = ink_patch(load(layer, view), box, largest=True)
                name = 'mouth_%s_%s.png' % (shape, view)
                Image.fromarray(patch).save(os.path.join(RIG, name))
                v['patches'][name] = dict(x=at[0], y=at[1])
                if verbose:
                    print('   %-6s from %-14s patch %dx%d at %s' % (
                        shape, layer, patch.shape[1], patch.shape[0], at))
        info['views'][view] = v
    with open(os.path.join(RIG, 'rig.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print('wrote', RIG)


def mouth_change_box(a, ref, mouth):
    """where the mouth is in this shape's cell: the one thing that changes against his neutral
    head, near the mouth. Not the biggest ink in the lower face (his moustache is bigger than his
    mouth) and not the whole window (his cells are the same drawing, but not to the pixel: the jaw
    line and the creases sit a pixel or two apart and would come across as a second line)."""
    fx0, fx1, fy0, fy1 = face_box(ref)
    wx0 = int(max(0, mouth['cx'] - 0.42 * mouth['w']))
    wx1 = int(min(a.shape[1], mouth['cx'] + 0.42 * mouth['w']))
    wy0 = int(max(0, mouth['y'] - 0.35 * mouth['h'] - 6))
    wy1 = int(min(a.shape[0], mouth['y'] + 1.30 * mouth['h']))
    # line the cell up with his neutral head first: the placement can land a pixel or two off
    best, bd = (0, 0), None
    for sy in range(-4, 5):
        for sx in range(-4, 5):
            M = np.float32([[1, 0, sx], [0, 1, sy]])
            w = cv2.warpAffine(a[..., :3].astype(np.float32), M, (a.shape[1], a.shape[0]))
            d = np.abs(w[wy0:wy1, wx0:wx1] - ref[wy0:wy1, wx0:wx1, :3].astype(np.float32)).mean()
            if bd is None or d < bd:
                bd, best = d, (sx, sy)
    M = np.float32([[1, 0, best[0]], [0, 1, best[1]]])
    a = cv2.warpAffine(a.astype(np.float32), M, (a.shape[1], a.shape[0])).astype(np.int16)
    d = np.abs(a[..., :3].astype(int) - ref[..., :3].astype(int)).max(2)
    win = np.zeros_like(d, np.uint8)
    win[wy0:wy1, wx0:wx1] = 1
    m = ((d > 55).astype(np.uint8) & win)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return (mouth['x'], mouth['y'], mouth['x'] + mouth['w'], mouth['y'] + mouth['h'])
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h, _ = st[i]
    return (int(x), int(y), int(x + w), int(y + h))


if __name__ == '__main__':
    build()
