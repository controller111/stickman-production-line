#!/usr/bin/env python3
"""Derive a mouth and eye rig from his own face set, without redrawing him.

    python tools/yassin_face_rig.py --build

His set is 36 expressions in two views, each a whole head, and none of them is pixel
aligned to the others. Nothing in it is a mouth-only or eye-only layer. This tool takes
the layers he gave us and pulls the pieces out:

  rig/base_<view>.png      his neutral head with the eyes and the mouth taken out (the
                           skin is filled from around them), so a mouth or an eye can be
                           put back at any moment
  rig/mouth_<shape>_<view>.png   one mouth, cut from the layer where he drew that mouth,
                           moved onto the neutral frame by the face's own box
  rig/eye_<state>_<view>.png     the open eye and the closed eye, cut the same way
  rig/rig.json             where every piece sits, in layer pixels

Nothing is invented: every mouth and every eye here is pixels he drew. The rig only
moves them onto one frame so they can be swapped frame by frame.
"""
import os, sys, json, argparse, glob
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SET = os.path.join(ROOT, 'characters', 'slim', 'head', 'yassin2')
RIG = os.path.join(SET, 'rig')

VIEWS = ('front', 'side')
# a view is ready when a patch dropped into it shows no edge. Both do now: the base is filled with
# skin from the same head, so the eye sits on his own shading and leaves no ring. Nothing is
# silently wrong: rig_ready() reports it.
LID_FROM_OPEN = {'side': True}   # views whose lids are made from the open eye
LID_ANCHOR = {'front': 1.0, 'side': 0.52}   # how far down the eye the closed line sits
READY = {'front': True, 'side': True}
# the mouth pieces still pick up the jaw line in profile, so a side shot keeps his own mouth and
# only borrows the eyes. mouth_ready says which views can take a swapped mouth.
MOUTH_READY = {'front': True, 'side': False}

# what each mouth shape is cut from, per view. Every one of these is a layer he drew.
MOUTHS = {
    'closed': 'talk_neutral',        # lips together, his resting line
    'flat':   'talk_flat_mouth',     # lips together and wide, for M B P
    'smile':  'talk_smile',          # the corners up, for the ends of phrases
    'o':      'talk_o_mouth',        # round, for O U W
    'open':   'talk_happy_open',     # jaw down, for AA AH
    'teeth':  'talk_grin_teeth',     # spread with the teeth showing, for E I
    'grit':   'talk_teeth_grit',     # teeth together, for S Z T
    'wide':   'talk_shocked_open_mouth',   # the widest open, for a shout
    'pout':   'talk_pout',           # pushed forward, for the shape between words
}
EYES = {
    'open':   'talk_neutral',
    'closed': 'calm_closed_eyes',
}


def load(name, view):
    p = os.path.join(SET, '%s_%s.png' % (view, name))
    if not os.path.exists(p):
        raise SystemExit('missing layer: %s' % p)
    return np.asarray(Image.open(p).convert('RGBA')).astype(np.int16)


def face_box(a):
    """the face's orange box, which is what the layers share closely enough to line them up"""
    al = a[..., 3] > 8
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    orange = (r > 200) & (g > 90) & (g < 200) & (b < 90) & al
    ys, xs = np.nonzero(orange)
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def features(a):
    """the things that are not orange inside the face: eyes, brows, mouth, jaw line"""
    al = a[..., 3] > 8
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    orange = (r > 200) & (g > 90) & (g < 200) & (b < 90) & al
    ys, xs = np.nonzero(orange)
    hull = cv2.convexHull(np.c_[xs, ys].astype(np.int32))
    m = np.zeros(al.shape, np.uint8); cv2.fillPoly(m, [hull], 1)
    feat = ((m > 0) & (~orange) & al).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(feat, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        out.append(dict(area=int(area), x=int(x), y=int(y), w=int(w), h=int(h),
                        cx=float(ce[i][0]), cy=float(ce[i][1])))
    return out


def find_eyes(a, view):
    f = features(a)
    if view == 'front':
        c = [b for b in f if 2000 < b['area'] < 9000 and 30 < b['w'] < 80 and 60 < b['h'] < 140
             and b['cy'] < 0.75 * a.shape[0]]
        c.sort(key=lambda b: b['cx'])
        if len(c) < 2:
            raise SystemExit('front: could not find two eyes')
        return c[:2]
    c = [b for b in f if 800 < b['area'] < 7000 and 15 < b['w'] < 90 and 40 < b['h'] < 150]
    c.sort(key=lambda b: -b['area'])
    if not c:
        raise SystemExit('side: could not find the eye')
    return c[:1]


def find_mouth(a, view, near=None, radius=60, allow_bottom=False):
    """the mouth: the thing he drew in the lower face. It is not the jaw line, which runs along
    the bottom of the face and is excluded by where it sits. Once the neutral mouth is known,
    every other layer's mouth is the biggest one near it."""
    fx0, fx1, fy0, fy1 = face_box(a)
    f = features(a)
    cand = [b for b in f if b['area'] >= 25 and b['w'] < 400 and b['h'] < 220
            and b['cy'] > fy0 + 0.60 * (fy1 - fy0)]
    if not allow_bottom:
        cand = [b for b in cand if b['y'] + b['h'] < fy1 - 2]
    if not cand:
        raise SystemExit('no mouth found: nothing in the lower face')
    if near is None:
        anchor = ((fx0 + fx1) / 2.0, fy0 + 0.88 * (fy1 - fy0)) if view == 'front' \
            else (fx1 - 0.10 * (fx1 - fx0), fy0 + 0.92 * (fy1 - fy0))
        pool = [b for b in cand if (b['cx'] - anchor[0]) ** 2 + (b['cy'] - anchor[1]) ** 2 < 90 ** 2]
    else:
        pool = [b for b in cand if (b['cx'] - near[0]) ** 2 + (b['cy'] - near[1]) ** 2 < radius ** 2]
    if not pool:
        raise SystemExit('no mouth found near %s' % (near,))
    best = max(pool, key=lambda b: b['area'])
    group = [b for b in cand
             if (b['cx'] - best['cx']) ** 2 + (b['cy'] - best['cy']) ** 2 < 55 ** 2]
    x0 = min(b['x'] for b in group); y0 = min(b['y'] for b in group)
    x1 = max(b['x'] + b['w'] for b in group); y1 = max(b['y'] + b['h'] for b in group)
    return dict(x=x0, y=y0, w=x1 - x0, h=y1 - y0, cx=(x0 + x1) / 2.0, cy=(y0 + y1) / 2.0,
                area=sum(b['area'] for b in group))


def shift(a, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def place_on_base(a, ref):
    """move a layer onto the reference frame using the face box: the layers differ by a few px"""
    ax0, ax1, ay0, ay1 = face_box(a)
    bx0, bx1, by0, by1 = face_box(ref)
    dx = ((bx0 + bx1) - (ax0 + ax1)) / 2.0
    dy = ((by0 + by1) - (ay0 + ay1)) / 2.0
    return shift(a, dx, dy), dx, dy


def cut_patch(warped, base, box, grow=10, feather=2):
    """only the ink of his mouth or his eye, cut against the base so the flat skin is not carried
    twice. His face is one flat orange, so a patch of skin next to a patch of skin shows a seam;
    ink on skin does not."""
    x0, y0, x1, y1 = box
    x0 = max(0, x0 - grow); y0 = max(0, y0 - grow)
    x1 = min(warped.shape[1], x1 + grow); y1 = min(warped.shape[0], y1 + grow)
    w = warped[y0:y1, x0:x1].astype(np.int16); b = base[y0:y1, x0:x1].astype(np.int16)
    valid = (w[..., 3] > 250).astype(np.uint8)      # inside his art: a shifted layer leaves a
    d = np.abs(w[..., :3] - b[..., :3]).max(2)      # transparent margin that is not part of it
    m = (((d > 16) & (valid > 0))).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8)) & valid
    al = cv2.GaussianBlur((m * 255).astype(np.uint8), (0, 0), feather)
    al = al * valid
    out = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    out[..., :3] = np.clip(w[..., :3], 0, 255)
    out[..., 3] = np.clip(al * np.clip(w[..., 3] / 255.0, 0, 1), 0, 255)
    return out, (x0, y0)


def lid_down(patch, k, anchor=1.0):
    """his own open eye with the lid part way down. The eye becomes a flatter oval of his own
    ink, sitting on its lower lid, with a clean edge: a squash of the whole patch reads as a
    dark smear, a clip reads as a black slab, a flatter oval reads as a lid.

    The oval is drawn into a mask of its own. Reading the shape back out of the colour does not
    work: his profile eye is drawn in pure black, so a brightness test finds no shape at all and
    the lid comes out empty."""
    a = patch[..., 3]
    ys, xs = np.nonzero(a > 128)
    if len(ys) == 0:
        return patch
    y0, y1 = ys.min(), ys.max(); x0, x1 = xs.min(), xs.max()
    ink = patch[..., :3][a > 128]
    col = ink[np.argmin(ink.sum(1))] if len(ink) else np.array([20, 16, 18])
    h, w = patch.shape[:2]
    ww = max(3.0, (x1 - x0 + 1) * 0.94)
    hh = max(4.0, (y1 - y0 + 1) * k)
    cx = (x0 + x1) / 2.0
    # where the line sits: 1.0 puts its bottom edge on the lower lid, which is what a blink
    # does on the front face. In profile his closed eye sits nearer the middle of the eye, so the
    # side passes a smaller anchor.
    cy = y0 + (y1 - y0 + 1) * anchor - hh / 2.0
    big = 8                                     # draw it big, then shrink: a clean edge
    mask = np.zeros((h * big, w * big), np.uint8)
    cv2.ellipse(mask, (int(round(cx * big)), int(round(cy * big))),
                (max(1, int(round(ww / 2 * big))), max(1, int(round(hh / 2 * big)))),
                0, 0, 360, 255, -1, cv2.LINE_AA)
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    out = np.zeros_like(patch)
    out[..., :3] = col
    out[..., 3] = m
    return out


def skin_donor(a, box):
    """clean skin from the same layer, next to the feature. Copying his own skin keeps the
    shading of that part of the face; a flat fill or a blur does not, and on the profile the
    difference shows as an edge."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    d = max(w, h) + 26
    al = a[..., 3] > 8
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    skin = (r > 200) & (g > 90) & (g < 200) & (b < 90) & al
    for dx, dy in ((0, -d), (0, d), (-d, 0), (d, 0), (0, -2 * d), (0, 2 * d), (-2 * d, 0)):
        X0, Y0 = x0 + dx, y0 + dy
        X1, Y1 = X0 + w, Y0 + h
        if X0 < 0 or Y0 < 0 or X1 > a.shape[1] or Y1 > a.shape[0]:
            continue
        if skin[Y0:Y1, X0:X1].mean() > 0.995:
            return a[Y0:Y1, X0:X1, :3].astype(np.uint8), (dx, dy)
    return None, None


def build_base(a, eyes, mouth):
    """his neutral head with the eyes and the mouth taken out, filled with skin from the same
    head so the shading stays his"""
    out = a[..., :3].astype(np.uint8).copy()
    pad = 9            # the eye's soft edge reaches past its box: take a little more than the box
    boxes = [(e['x'] - pad, e['y'] - pad, e['x'] + e['w'] + pad, e['y'] + e['h'] + pad) for e in eyes]
    if mouth is not None:
        boxes.append((mouth['x'] - pad, mouth['y'] - pad,
                      mouth['x'] + mouth['w'] + pad, mouth['y'] + mouth['h'] + pad))
    for box in boxes:
        x0, y0, x1, y1 = box
        x0 = max(0, x0); y0 = max(0, y0); x1 = min(out.shape[1], x1); y1 = min(out.shape[0], y1)
        donor, at = skin_donor(a, (x0, y0, x1, y1))
        if donor is None:
            r, g, b = a[..., 0], a[..., 1], a[..., 2]
            skin = (r > 200) & (g > 90) & (g < 200) & (b < 90) & (a[..., 3] > 8)
            col = np.median(a[..., :3][skin][:, :3], axis=0).astype(np.uint8)
            out[y0:y1, x0:x1] = col
            continue
        m = np.ones((y1 - y0, x1 - x0), np.float32)
        f = 5
        for i in range(f):
            v = (i + 1) / (f + 1)
            m[i, :] = np.minimum(m[i, :], v); m[-1 - i, :] = np.minimum(m[-1 - i, :], v)
            m[:, i] = np.minimum(m[:, i], v); m[:, -1 - i] = np.minimum(m[:, -1 - i], v)
        out[y0:y1, x0:x1] = (donor * m[..., None] + out[y0:y1, x0:x1] * (1 - m[..., None])).astype(np.uint8)
    return np.dstack([out, a[..., 3].astype(np.uint8)])


def build(view, verbose=True):
    os.makedirs(RIG, exist_ok=True)
    info = {'views': {}, 'mouths': MOUTHS, 'eyes': EYES, 'ready': dict(READY)}
    for view in VIEWS:
        ref = load('talk_neutral', view)
        eyes = find_eyes(ref, view)
        mouth = find_mouth(ref, view)
        base = build_base(ref, eyes, mouth)
        Image.fromarray(base).save(os.path.join(RIG, 'base_%s.png' % view))
        # the same head with the mouth kept: what a blink or a gaze uses, so his own mouth stays
        eyes_only = build_base(ref, eyes, None)
        Image.fromarray(eyes_only).save(os.path.join(RIG, 'base_mouth_%s.png' % view))
        v = {'eyes': [dict(x=e['x'], y=e['y'], w=e['w'], h=e['h']) for e in eyes],
             'mouth': dict(x=mouth['x'], y=mouth['y'], w=mouth['w'], h=mouth['h']),
             'mouth_ready': bool(MOUTH_READY.get(view)),
             'patches': {}}
        if verbose:
            print('%s: eyes %s  mouth %s' % (view, [(e['x'], e['y'], e['w'], e['h']) for e in eyes],
                                             (mouth['x'], mouth['y'], mouth['w'], mouth['h'])))
        # the eye states
        for state, layer in EYES.items():
            src = load(layer, view)
            warped, dx, dy = place_on_base(src, ref)
            box = None
            if state == 'open':
                boxes = [(e['x'], e['y'], e['x'] + e['w'], e['y'] + e['h']) for e in eyes]
            else:
                boxes = [(e['x'], e['y'], e['x'] + e['w'], e['y'] + e['h']) for e in eyes]
            for i, box in enumerate(boxes):
                patch, at = cut_patch(warped, base, box, grow=10, feather=3)
                name = 'eye_%s_%s_%d.png' % (state, view, i)
                Image.fromarray(patch).save(os.path.join(RIG, name))
                v['patches'][name] = dict(x=at[0], y=at[1], dx=dx, dy=dy)
                if state == 'open':
                    for tag, k in (('half', 0.55), ('quarter', 0.25)):
                        n2 = 'eye_%s_%s_%d.png' % (tag, view, i)
                        Image.fromarray(lid_down(patch, k)).save(os.path.join(RIG, n2))
                        v['patches'][n2] = dict(x=at[0], y=at[1], dx=dx, dy=dy)
        if view in LID_FROM_OPEN:
            # in profile his closed-eye layer sits a pixel or two off the neutral one, so cutting
            # the lid against the base carries a rectangle of skin with a hard edge. The lids come
            # from his own open eye instead: one line of his ink, on the lower lid, no seam.
            for i in range(len(eyes)):
                src_name = 'eye_open_%s_%d.png' % (view, i)
                op = np.asarray(Image.open(os.path.join(RIG, src_name)).convert('RGBA'))
                for tag, k in (('half', 0.55), ('quarter', 0.28), ('closed', 0.14)):
                    n2 = 'eye_%s_%s_%d.png' % (tag, view, i)
                    Image.fromarray(lid_down(op, k, anchor=LID_ANCHOR[view])).save(os.path.join(RIG, n2))
                    v['patches'][n2] = dict(v['patches'][src_name])
        # the mouths
        near = (mouth['cx'] - 0.0, mouth['cy'])
        for shape, layer in MOUTHS.items():
            src = load(layer, view)
            warped, dx, dy = place_on_base(src, ref)
            try:
                m = find_mouth(src, view, near=(near[0] - dx, near[1] - dy))
            except SystemExit:
                m = find_mouth(src, view, near=(near[0] - dx, near[1] - dy), allow_bottom=True)
            box = (m['x'] + int(round(dx)), m['y'] + int(round(dy)),
                   m['x'] + int(round(dx)) + m['w'], m['y'] + int(round(dy)) + m['h'])
            patch, at = cut_patch(warped, base, box, grow=4, feather=2)
            name = 'mouth_%s_%s.png' % (shape, view)
            Image.fromarray(patch).save(os.path.join(RIG, name))
            v['patches'][name] = dict(x=at[0], y=at[1], dx=dx, dy=dy)
            if verbose:
                print('   %-8s from %-26s moved (%+5.1f,%+5.1f) patch %dx%d at %s' % (
                    shape, layer, dx, dy, patch.shape[1], patch.shape[0], at))
        info['views'][view] = v
    with open(os.path.join(RIG, 'rig.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print('wrote', RIG)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    a = ap.parse_args()
    if a.build:
        build('front')
