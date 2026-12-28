#!/usr/bin/env python3
"""The living still: his plate, his pixels, one part of his own picture breathing.

No rig, no rebuilt body. Her silhouette is lifted straight out of his plate (the clean background
is his plate with her painted out, so the difference between the two IS her pixels), and the only
thing that happens is that those pixels move by a pixel or two on a slow cycle. The background
stays his untouched plate, so nothing can swim.

    python tools/qanaa_living_still.py --plate 5 --start 12.2083 --dur 8.375 --move right
    python tools/qanaa_living_still.py --plate 5 --still

Motion, all of it: breath scale 1 +-0.005, sway +-0.5 degrees, vertical rise 1.5 px, all pivoting
on her feet. Breath runs two cycles over the shot, sway one, both sine, so at the last frame she is
exactly where she started.
"""
import os, sys, argparse, subprocess
import numpy as np, cv2
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
PL = os.path.join(REPO, 'films', 'qanaa', 'plates')
OUT = os.path.join(ROOT, 'out', 'qanaa')
MASTER = os.path.join(OUT, 'qanaa_film_v6_voice.mp4')
FF = '/opt/instinct/media/bin/ffmpeg'

FPS, OW, OH = 24, 1280, 720
PW, PH = 2048, 1152
BREATH = 0.005        # +-0.5 % scale
SWAY_DEG = 0.5        # +-0.5 degrees
RISE = 1.5            # px
AMP = 0.07            # same camera amplitude as qanaa_film_cut


# ---------------------------------------------------------------- his plate and her pixels
def load_plate(n):
    return np.asarray(Image.open(os.path.join(PL, 'reference', '%02d.webp' % n)).convert('RGB'))


def load_clean(n):
    """his clean plate, aligned onto the reference frame. The clean set is a few px larger on every
    side, so the offset is found by matching the room, not assumed."""
    p = os.path.join(PL, 'background_no_girl', '%02d.webp' % n)
    bg = np.asarray(Image.open(p).convert('RGB')).astype(np.int16)
    ref = np.asarray(Image.open(os.path.join(PL, 'reference', '%02d.webp' % n)).convert('RGB')).astype(np.int16)
    if bg.shape[:2] == ref.shape[:2]:
        return bg
    best = None
    for dy in range(0, bg.shape[0] - PH + 1):
        for dx in range(0, bg.shape[1] - PW + 1):
            c = bg[dy:dy + PH, dx:dx + PW]
            d = float(np.abs(ref - c).mean())
            if best is None or d < best[0]:
                best = (d, dx, dy)
    _, dx, dy = best
    return bg[dy:dy + PH, dx:dx + PW]


def girl_mask(ref, clean, keep_largest=True, min_area=4000):
    """what he drew her with: the pixels that differ between his plate and the same plate with her
    painted out. Threshold high so the jpeg edges of the room do not come with it."""
    d = np.abs(ref.astype(np.int16) - clean.astype(np.int16)).sum(2)
    m = (d > 90).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    blobs = [c for c in range(1, n) if st[c][4] >= min_area]
    if not blobs:
        raise SystemExit('no silhouette found in this plate')
    if keep_largest:
        # the girl is the tallest blob, not the widest: the teddy at her feet is a separate one
        blobs.sort(key=lambda c: st[c][3], reverse=True)
        blobs = blobs[:1]
    for c in blobs:
        out[lab == c] = 1
    return out


def build(n):
    ref = load_plate(n)
    clean = load_clean(n)
    m = girl_mask(ref, clean)
    ys, xs = np.nonzero(m)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    # her pixels, with a 1.5 px soft edge so she does not sit on the plate as a cut-out
    a = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    layer = np.dstack([ref, np.asarray(a)]).astype(np.uint8)
    layer = Image.fromarray(layer, 'RGBA')

    # the plate she moves over: HIS plate, untouched. Filling her out with the clean set looked
    # right at rest and showed a ragged patch behind her hair as soon as she moved, because the
    # clean set is a hair's width off his. Over his own plate, the 1-2 px she uncovers at her
    # outline is her own line, so there is nothing to see.
    bg = ref.copy()
    pivot = ((box[0] + box[2]) / 2.0, float(box[3]))       # her feet, the line she stands on
    return bg, layer, pivot, box, m


# ---------------------------------------------------------------- the only motion
def transform(u):
    """-> (scale, radians, dy) at shot progress u in [0,1]. Both sines finish where they started."""
    breath = np.sin(2 * np.pi * 2 * u)
    sway = np.sin(2 * np.pi * 1 * u)
    return 1.0 + BREATH * breath, np.radians(SWAY_DEG * sway), -RISE * breath


def warp(layer, pivot, scale, theta, dy):
    px, py = pivot
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    A = scale * R
    t = np.array([px, py]) - A @ np.array([px, py]) + np.array([0.0, dy])
    M = np.eye(3)
    M[:2, :2] = A
    M[:2, 2] = t
    Mi = np.linalg.inv(M)
    co = tuple(Mi[:2].ravel())
    return layer.transform(layer.size, Image.AFFINE, co, resample=Image.BICUBIC)


# ---------------------------------------------------------------- camera, same as the film
def ease(t):
    return t * t * (3 - 2 * t)


def crop_for(t, move, cx=0.5, cy=0.5):
    u = ease(min(1.0, max(0.0, t)))
    if move == 'detail':
        s = 1.45 + 0.04 * u
    else:
        s = 1.0 + AMP * u if move == 'in' else (1.0 + AMP if move == 'settle' else 1.0 + AMP * 0.6)
    if move == 'settle':
        s = 1.0 + AMP * (1.0 - u)
    w, h = PW / s, PH / s
    ccx, ccy = cx * PW, cy * PH
    if move == 'left':
        ccx = ccx + (0.5 - u) * 0.05 * PW
    elif move == 'right':
        ccx = ccx - (0.5 - u) * 0.05 * PW
    x0 = min(max(0.0, ccx - w / 2.0), PW - w)
    y0 = min(max(0.0, ccy - h / 2.0), PH - h)
    return x0, y0, x0 + w, y0 + h


def frame_at(bg, layer, pivot, n, dur, move, cx, cy, i, nf):
    scale, theta, dy = transform(i / max(1, nf - 1))
    lay = warp(layer, pivot, scale, theta, dy) if i else layer
    base = Image.fromarray(bg)
    base.alpha_composite(lay) if base.mode == 'RGBA' else base.paste(lay, (0, 0), lay)
    box = crop_for(i / max(1, nf - 1), move, cx, cy)
    return base.convert('RGB').resize((OW, OH), Image.BICUBIC, box=tuple(int(round(v)) for v in box))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', type=int, default=5)
    ap.add_argument('--start', type=float, default=12.208333333)
    ap.add_argument('--dur', type=float, default=8.375)
    ap.add_argument('--move', default='right')
    ap.add_argument('--cx', type=float, default=0.5)
    ap.add_argument('--cy', type=float, default=0.5)
    ap.add_argument('--name', default=None)
    ap.add_argument('--still', action='store_true')
    ap.add_argument('--no-audio', action='store_true')
    a = ap.parse_args()

    bg, layer, pivot, box, m = build(a.plate)
    ys, xs = np.nonzero(m)
    print('plate %02d: her silhouette %d px, box %s, pivot (feet) %s' % (a.plate, len(xs), box, pivot))
    nf = int(round(a.dur * FPS))
    name = a.name or ('living_plate%02d' % a.plate)
    os.makedirs(OUT, exist_ok=True)

    if a.still:
        for tag, i in (('first', 0), ('peak', nf // 8)):
            fr = frame_at(bg, layer, pivot, a.plate, a.dur, a.move, a.cx, a.cy, i, nf)
            fr.save(os.path.join(OUT, '%s_%s.png' % (name, tag)))
            print('wrote', os.path.join(OUT, '%s_%s.png' % (name, tag)))
        Image.fromarray(bg).save(os.path.join(OUT, '%s_bg.png' % name))
        layer.save(os.path.join(OUT, '%s_layer.png' % name))
        return

    silent = os.path.join(OUT, name + '_silent.mp4')
    p = subprocess.Popen([FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (OW, OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                          '-pix_fmt', 'yuv420p', silent], stdin=subprocess.PIPE)
    for i in range(nf):
        fr = frame_at(bg, layer, pivot, a.plate, a.dur, a.move, a.cx, a.cy, i, nf)
        p.stdin.write(np.asarray(fr, np.uint8).tobytes())
    p.stdin.close()
    p.wait()
    print('wrote', silent, nf, 'frames')

    if a.no_audio:
        return
    final = os.path.join(OUT, name + '.mp4')
    subprocess.run([FF, '-y', '-loglevel', 'error', '-ss', '%.4f' % a.start, '-t', '%.4f' % a.dur,
                    '-i', MASTER, '-i', silent, '-map', '1:v:0', '-map', '0:a:0',
                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', final], check=True)
    print('wrote', final)


if __name__ == '__main__':
    main()
