"""Move only what has to move on her face: the eyes for the blink, the mouth for speech.

His drawn head stays exactly as he drew it - his face, his hair, his proportions. The finder below
works from the drawing in front of it: it takes the face as the largest skin-coloured mass, then
the dark ink inside that mass, and calls the widest one in the upper part the eye and the lowest
one the mouth. It reports what it found and refuses when the answer is not clean.

The two things it puts back come from the sheet's own cells, scaled to the size of the feature that
was already there, and coloured with that feature's own colour, so nothing new is drawn.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import girl_mount as GM

PLATES = '/workspace/stickman-production-line/films/qanaa/plates'


def load_plate(plate):
    ref = Image.open(os.path.join(PLATES, 'reference', '%s.webp' % plate)).convert('RGB')
    p = os.path.join(PLATES, 'background_no_girl', '%s.webp' % plate)
    cln = Image.open(p).convert('RGB') if os.path.exists(p) else None
    if cln is not None and cln.size != ref.size:
        cln = cln.resize(ref.size, Image.LANCZOS)
    return np.asarray(ref).astype(np.int16), (None if cln is None else np.asarray(cln).astype(np.int16))


def face_mask(ref, cln=None):
    R, G, B = ref[..., 0], ref[..., 1], ref[..., 2]
    skin = (R > 150) & (G > 70) & (G < 200) & (B < 120) & (R - B > 80) & (R - G > 30)
    if cln is not None:
        skin &= (np.abs(ref - cln).sum(2) > 40)
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(skin, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    m = (lab == i)
    return m


def holes_of(m):
    """The regions enclosed by the face: the eye and the mouth are holes in the skin, not skin."""
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min() - 1, ys.max() + 2, xs.min() - 1, xs.max() + 2
    sub = np.zeros((y1 - y0, x1 - x0), np.uint8)
    sub[1:-1, 1:-1] = (~m[y0 + 1:y1 - 1, x0 + 1:x1 - 1]).astype(np.uint8)
    ff = sub.copy()
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 1)
    holes = (sub == 1) & (ff == 0)
    out = np.zeros_like(m)
    out[y0 + 1:y1 - 1, x0 + 1:x1 - 1] = holes[1:-1, 1:-1]
    return out


def features(ref, fm):
    """Everything darker than the face's own skin, inside the face.

    His face is one flat skin tone with a few darker marks on it: the eye, the mouth, and the
    shading on the side plane of the block. The marks that matter sit well below the skin's own
    brightness, so the test is relative to the skin in front of it, not a fixed colour. The face's
    outline is darker still, but it is one ring around the whole box and is dropped by size.
    """
    ys, xs = np.nonzero(fm)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    fw, fh = x1 - x0 + 1, y1 - y0 + 1
    sub = slice(y0, y1 + 1), slice(x0, x1 + 1)
    R = ref[..., 0].astype(int)[sub]
    B = ref[..., 2].astype(int)[sub]
    skinR = float(np.median(R[fm[sub]]))
    # the eye and the mouth are holes in the skin, so close the face over them and keep only what
    # is well inside its own outline; the shadow under the jaw is cooler than the skin, the ink
    # on the face is warmer, and that separates the two
    # pad first: opencv's default border value lets an erosion keep the mask full right up to the
    # edge of the array, which would keep every boundary blob
    P = 10
    pad = np.zeros((fh + 2 * P, fw + 2 * P), np.uint8)
    pad[P:P + fh, P:P + fw] = fm[sub]
    pad = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    dist = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[P:P + fh, P:P + fw]
    filled = cv2.erode(pad, np.ones((5, 5), np.uint8))[P:P + fh, P:P + fw].astype(bool)
    ink = ((R < 0.78 * skinR) & (R >= B - 4) & filled).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, 8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 30:
            continue
        # a mark that reaches the edge of the face is its silhouette or its shading; the eye and
        # the mouth are islands with clear skin all round them
        if float(dist[lab == i].max()) < 3.0:
            continue
        if w > 0.7 * fw or h > 0.7 * fh:
            continue  # the face outline, or the side plane of the block
        # a mark that touches the edge of the face is part of its silhouette or its shading;
        # the eye and the mouth are islands well inside it
        blobs.append(dict(i=i, x=int(x + x0), y=int(y + y0), w=int(w), h=int(h), area=int(area),
                          cx=float(cen[i][0] + x0), cy=float(cen[i][1] + y0),
                          rel=float(cen[i][1] / fh), darkR=float(np.median(R[lab == i]))))
    if len(blobs) < 2:
        return None, blobs
    blobs.sort(key=lambda b: b['cy'])
    mouth = blobs[-1]
    above = [b for b in blobs if b['cy'] < mouth['cy'] - 6]
    if not above:
        return None, blobs
    # his eye is the darkest ink on the face; a strand of hair lying across the forehead is
    # inside the face too but it is brown, not black
    eye = min(above, key=lambda b: b['darkR'])
    if eye['cy'] >= mouth['cy'] - 6:
        return None, blobs
    lab_full = np.zeros(fm.shape, np.int32)
    lab_full[y0:y1 + 1, x0:x1 + 1] = lab
    return dict(eye=eye, mouth=mouth, face=(x0, y0, x1, y1), lab=lab_full, blobs=blobs,
                skinR=skinR), blobs


def colour_of(ref, lab, blob):
    m = (lab == blob['i'])
    px = ref[m]
    return tuple(int(v) for v in np.median(px, 0))


def cell_stamp(row, col, what):
    """One feature off a sheet cell: a closed eye, or an open mouth.

    The cells are whole faces - two eyes, two brows, lashes, a mouth - so the feature is picked by
    where it sits on the face: the eye from the upper band, one side only; the mouth from the
    lower band, the largest mark there.
    """
    art, off, k = GM.mount(row, col)
    a = np.asarray(art)
    rgb, al = a[..., :3].astype(int), a[..., 3] > 128
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    skin = (R > 150) & (G > 70) & (G < 190) & (B < 110) & (R - B > 90) & al
    n, lab, st, cen = cv2.connectedComponentsWithStats(skin.astype(np.uint8), 8)
    if n < 2:
        raise SystemExit('no face in cell %d,%d' % (row, col))
    fi = 1 + int(np.argmax(st[1:, 4]))
    fm = (lab == fi)
    ys, xs = np.nonzero(fm)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    fh, fw = y1 - y0 + 1, x1 - x0 + 1
    dark = fm & (R + G + B < 380)
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(dark, 8)
    cands = []
    for i in range(1, n2):
        x, y, w, h, area = st2[i]
        if area < 25:
            continue
        rel = (cen2[i][1] - y0) / fh
        rx = (cen2[i][0] - x0) / fw
        cands.append(dict(i=i, x=x, y=y, w=w, h=h, area=area, cx=cen2[i][0], cy=cen2[i][1],
                          rel=rel, rx=rx))
    if what == 'eye':
        pool = [c for c in cands if 0.22 <= c['rel'] <= 0.58 and 0.12 <= c['rx'] <= 0.48]
        if not pool:
            raise SystemExit('no eye band mark in cell %d,%d' % (row, col))
        c = max(pool, key=lambda c: c['area'])
    else:
        pool = [c for c in cands if 0.58 <= c['rel'] <= 0.95]
        if not pool:
            raise SystemExit('no mouth band mark in cell %d,%d' % (row, col))
        c = max(pool, key=lambda c: c['area'])
    m = (lab2 == c['i'])
    ys, xs = np.nonzero(m)
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    col_med = tuple(int(v) for v in np.median(rgb[m], 0))
    print('  cell %d,%d %s: %dx%d at rel %.2f rx %.2f' % (row, col, what, sub.shape[1],
                                                          sub.shape[0], c['rel'], c['rx']))
    return sub, col_med, c


def erase(base, lab, blob, skin_colour, pad=2):
    m = (lab == blob['i']).astype(np.uint8)
    m = cv2.dilate(m, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)).astype(bool)
    base[m] = np.array(skin_colour, np.int16)
    return base


def paste_stamp(base, mask, bbox, colour):
    """Put a binary stamp into bbox, colourised, antialiased."""
    x0, y0, x1, y1 = bbox
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    m = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    m = np.clip(m, 0, 1)[..., None]
    region = base[y0:y1, x0:x1].astype(np.float32)
    col = np.array(colour, np.float32)[None, None, :]
    base[y0:y1, x0:x1] = (col * m + region * (1 - m)).astype(np.int16)
    return base


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', required=True)
    ap.add_argument('--eye-cell', default='2,3')
    ap.add_argument('--mouth-cell', default='4,5')
    ap.add_argument('--out', default='feature')
    ap.add_argument('--crop', default=None, help='x0,y0,x1,y1 in plate px')
    ap.add_argument('--size', default='1280x720')
    ap.add_argument('--only', default='both', choices=['both', 'eye', 'mouth'])
    ap.add_argument('--grow', type=float, default=1.0, help='mouth scale relative to his own')
    ap.add_argument('--eye-grow', type=float, default=1.4)
    ap.add_argument('--keep-original', action='store_true')
    ap.add_argument('--dump-stamps', action='store_true')
    a = ap.parse_args()

    ref, cln = load_plate(a.plate)
    fm = face_mask(ref, cln)
    if fm is None:
        raise SystemExit('no face found on plate %s' % a.plate)
    f, blobs = features(ref, fm)
    if f is None:
        print('REFUSING: features not clean on plate', a.plate)
        for b in blobs:
            print('  blob', b['x'], b['y'], b['w'], b['h'], b['area'], 'rel %.2f' % b['rel'])
        raise SystemExit(1)
    print('face', f['face'])
    print('eye', f['eye'])
    print('mouth', f['mouth'])

    base = ref.copy()
    fm_ = fm
    skin_col = tuple(int(v) for v in np.median(ref[fm_], 0))
    print('skin colour', skin_col)
    eye_col = colour_of(ref, f['lab'], f['eye'])
    mouth_col = colour_of(ref, f['lab'], f['mouth'])
    print('eye colour', eye_col, 'mouth colour', mouth_col)

    if a.dump_stamps:
        for nm, rr, what in (('eye', a.eye_cell, 'eye'), ('mouth', a.mouth_cell, 'mouth')):
            r_, c_ = [int(v) for v in rr.split(',')]
            stx, _, _ = cell_stamp(r_, c_, what)
            Image.fromarray((stx * 255).astype(np.uint8)).resize(
                (stx.shape[1] * 8, stx.shape[0] * 8), Image.NEAREST).save('/downloads/stamp_%s.png' % nm)
            print('stamp', nm, stx.shape)
    if a.only in ('both', 'eye'):
        er, ec = [int(v) for v in a.eye_cell.split(',')]
        st, col, c = cell_stamp(er, ec, 'eye')
        e = f['eye']
        if not a.keep_original:
            base = erase(base, f['lab'], e, skin_col, pad=3)
        # his eye is a tall mark; a shut eye is a low one - keep his width, sit it on his centre
        w = max(6, int(round(e['w'] * a.eye_grow)))
        h = max(4, int(round(w * st.shape[0] / max(1, st.shape[1]))))
        bx = int(round(e['cx'] - w / 2)); by = int(round(e['cy'] - h / 2))
        base = paste_stamp(base, st, (bx, by, bx + w, by + h), eye_col)
        print('shut eye stamp %dx%d at %d,%d from cell %s' % (w, h, bx, by, a.eye_cell))
    if a.only in ('both', 'mouth'):
        mr, mc = [int(v) for v in a.mouth_cell.split(',')]
        st, col, c = cell_stamp(mr, mc, 'mouth')
        m = f['mouth']
        if not a.keep_original:
            base = erase(base, f['lab'], m, skin_col, pad=3)
        w = max(6, int(round(m['w'] * a.grow)))
        h = max(4, int(round(w * st.shape[0] / max(1, st.shape[1]))))
        bx = int(round(m['cx'] - w / 2)); by = int(round(m['cy'] - h / 2))
        base = paste_stamp(base, st, (bx, by, bx + w, by + h), mouth_col)
        print('open mouth stamp %dx%d at %d,%d from cell %s' % (w, h, bx, by, a.mouth_cell))

    out = Image.fromarray(base.astype(np.uint8))
    if a.crop:
        out = out.crop(tuple(int(v) for v in a.crop.split(',')))
    W, H = [int(v) for v in a.size.split('x')]
    out = out.resize((W, H), Image.LANCZOS)
    path = '/downloads/%s.png' % a.out
    out.save(path)
    print('wrote', path, out.size)


if __name__ == '__main__':
    main()
