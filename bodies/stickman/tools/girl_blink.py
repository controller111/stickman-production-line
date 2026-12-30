"""Blink and speak from his own marks, not from a sheet.

His eye is an 11 by 38 dark oval in his own ink on his own face. A blink is that same oval
squashed to a fifth of its height with a slight downward bow. An open mouth is his own mouth
stretched to twice its height. Same pixels, same colour, same line weight; nothing is drawn and
nothing is imported from a face design that was not made for this head.

    python3 girl_blink.py --plate 04 --out blink04
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import girl_feature as GF


def soft_fill(base, lab, blob, skin, pad=3, feather=5):
    """Take the mark out of his face and put his own skin back, feathered so no ring is left."""
    m = (lab == blob['i']).astype(np.float32)
    m = cv2.dilate(m, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    a = cv2.GaussianBlur(m, (2 * feather + 1, 2 * feather + 1), 0)[..., None]
    region = base.astype(np.float32)
    base = (np.array(skin, np.float32)[None, None, :] * a + region * (1 - a)).astype(np.int16)
    return base


def crop_to(mask):
    ys, xs = np.nonzero(mask)
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def squashed(mask, w, h, bow=1.6):
    """His mark, resized, with a slight downward bow through the middle."""
    m = crop_to(mask)
    out = cv2.resize(m.astype(np.float32), (max(1, w), max(1, h)), interpolation=cv2.INTER_AREA)
    out = np.clip(out, 0, 1)
    # a shut lid tapers at both ends; without this a squashed oval reads as a bar
    cols = out.shape[1]
    taper = np.sin(np.pi * (np.arange(cols) + 0.5) / cols) ** 0.6
    out = out * taper[None, :]
    if bow and out.shape[0] > 2:
        cols = out.shape[1]
        for x in range(cols):
            dy = int(round(bow * np.sin(np.pi * x / max(1, cols - 1))))
            if dy:
                out[:, x] = np.roll(out[:, x], dy)
                if dy > 0:
                    out[:dy, x] = 0
                else:
                    out[dy:, x] = 0
    return out


def put(base, stamp, bbox, colour, feather=1):
    x0, y0, x1, y1 = bbox
    s = cv2.resize(stamp, (max(1, x1 - x0), max(1, y1 - y0)), interpolation=cv2.INTER_LINEAR)
    # resizing a thin mask thins its ink to almost nothing; put the density back so the mark is as
    # solid as his own before it is feathered
    s = np.clip((s - 0.30) / 0.35, 0, 1)
    if feather:
        s = cv2.GaussianBlur(s, (2 * feather + 1, 2 * feather + 1), 0)
        s = np.clip(s * 1.6, 0, 1)
    s = np.clip(s, 0, 1)[..., None]
    region = base[y0:y1, x0:x1].astype(np.float32)
    base[y0:y1, x0:x1] = (np.array(colour, np.float32)[None, None, :] * s +
                          region * (1 - s)).astype(np.int16)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', default='04')
    ap.add_argument('--eye-squash', type=float, default=0.2)
    ap.add_argument('--eye-widen', type=float, default=1.15)
    ap.add_argument('--bow', type=float, default=1.6)
    ap.add_argument('--mouth-stretch', type=float, default=2.0)
    ap.add_argument('--out', default='blink')
    ap.add_argument('--crop', default='380,170,640,430')
    ap.add_argument('--zoom', type=int, default=2)
    a = ap.parse_args()

    ref, cln = GF.load_plate(a.plate)
    fm = GF.face_mask(ref, cln)
    f, blobs = GF.features(ref, fm)
    if f is None:
        raise SystemExit('features not clean on plate %s' % a.plate)
    skin = tuple(int(v) for v in np.median(ref[fm], 0))
    eye, mouth = f['eye'], f['mouth']
    print('eye', eye['x'], eye['y'], eye['w'], eye['h'], 'mouth', mouth['x'], mouth['y'],
          mouth['w'], mouth['h'], 'skin', skin)
    face_bottom = f['face'][3]

    lab = f['lab']
    eye_mask = (lab == eye['i']).astype(np.float32)
    mouth_mask = (lab == mouth['i']).astype(np.float32)

    # shut eye
    shut = ref.copy()
    shut = soft_fill(shut, lab, eye, skin)
    ew = int(round(eye['w'] * a.eye_widen))
    eh = max(2, int(round(eye['h'] * a.eye_squash)))
    st = squashed(eye_mask, ew, eh, bow=a.bow)
    ex = int(round(eye['cx'] - ew / 2))
    ey = int(round(eye['cy'] - eh / 2))
    shut = put(shut, st, (ex, ey, ex + ew, ey + eh), tuple(int(v) for v in np.median(
        ref[eye_mask > 0], 0)))

    # open mouth
    speak = ref.copy()
    speak = soft_fill(speak, lab, mouth, skin)
    mw = int(round(mouth['w'] * 1.1))
    mh = int(round(mouth['h'] * a.mouth_stretch))
    my = int(round(mouth['cy'] - mh / 2))
    if my + mh > face_bottom - 4:          # never run past the chin line
        my = face_bottom - 4 - mh
    mx = int(round(mouth['cx'] - mw / 2))
    ms = cv2.resize(crop_to(mouth_mask).astype(np.float32), (mw, mh),
                    interpolation=cv2.INTER_LINEAR)
    speak = put(speak, ms, (mx, my, mx + mw, my + mh), tuple(int(v) for v in np.median(
        ref[mouth_mask > 0], 0)))
    print('shut eye %dx%d at %d,%d ; open mouth %dx%d at %d,%d (chin %d)' % (
        ew, eh, ex, ey, mw, mh, mx, my, face_bottom))

    x0, y0, x1, y1 = [int(v) for v in a.crop.split(',')]
    panels = []
    for img, tag in ((ref, 'eyes open'), (shut, 'eyes shut'), (ref, 'mouth closed'),
                     (speak, 'mouth open')):
        full = Image.fromarray(img.astype(np.uint8)).resize((1280, 720), Image.LANCZOS)
        c = full.crop((x0, y0, x1, y1))
        c = c.resize((c.width * a.zoom, c.height * a.zoom), Image.LANCZOS)
        panels.append((c, tag))
    for img, tag in ((shut, 'shut'), (speak, 'speak')):
        Image.fromarray(img.astype(np.uint8)).save('/downloads/%s_%s.png' % (a.out, tag))

    W = sum(p.width for p, _ in panels) + 8 * len(panels)
    H = panels[0][0].height + 28
    out = Image.new('RGB', (W, H), (18, 18, 20))
    from PIL import ImageDraw
    d = ImageDraw.Draw(out)
    x = 0
    for p, tag in panels:
        out.paste(p, (x, 28))
        d.text((x + 6, 9), tag, fill=(255, 235, 120))
        x += p.width + 8
    path = '/downloads/%s_pair.png' % a.out
    out.save(path)
    print('wrote', path, out.size)


if __name__ == '__main__':
    main()
