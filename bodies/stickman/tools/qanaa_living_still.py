#!/usr/bin/env python3
"""The living still: his plate, his pixels, one part of his own picture breathing.

No rig, no rebuilt body, no redraw. Two ways in, both keeping his pixels:

  silhouette  her shape is the difference between his plate and his clean plate (the same plate
              with her painted out), so the pixels are his, line and palette included.
  region      for a plate whose clean version is identical (the announcer plates have no girl in
              them), a feathered region over him is warped instead; the seam disappears into the
              dark studio behind him.

The only motion is a slow breath: scale, sway and rise, pivoting on the feet, plus an optional
second pivot that pins a hand to what it touches. Both sines finish a whole number of cycles over
the shot, so the last frame is exactly the first pose.

    python tools/qanaa_living_still.py --plate 5 --start 12.2083 --dur 8.375 --move right
    python tools/qanaa_living_still.py --plate 5 --amp 2 --pin auto --name living_plate05_x2
    python tools/qanaa_living_still.py --plate 3 --mode region --mouth --start 27.875 --dur 6.583
"""
import os, sys, argparse, subprocess, wave
import numpy as np, cv2
from PIL import Image, ImageFilter, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
PL = os.path.join(REPO, 'films', 'qanaa', 'plates')
OUT = os.path.join(ROOT, 'out', 'qanaa')
MASTER = os.path.join(OUT, 'qanaa_film_v6_voice.mp4')
FF = '/opt/instinct/media/bin/ffmpeg'

FPS, OW, OH = 24, 1280, 720
PW, PH = 2048, 1152
BREATH, SWAY_DEG, RISE = 0.005, 0.5, 1.5     # at --amp 1
AMP = 0.07                                   # same camera amplitude as qanaa_film_cut

# his mouth patch, same recipe and same numbers as the accepted announcer sample
INK = (26, 20, 16)
MOUTH_DARK = (54, 33, 26)
MOUTH_DEEP = (34, 22, 18)
# c is the centre of the mouth HE drew on that plate, and mw/oh are the size of it: the animated
# mouth is never smaller than his, so the shot cannot jump against the static plates beside it
PATCH = {
    15: dict(clear=[(884, 522), (1000, 540), (982, 606), (886, 610)], c=(934, 573), mw=100, oh=68),
    3:  dict(clear=[(886, 526), (958, 536), (952, 606), (896, 604)], c=(926, 573), mw=70, oh=70),
}


# ---------------------------------------------------------------- his plate and his pixels
def load_plate(n):
    return np.asarray(Image.open(os.path.join(PL, 'reference', '%02d.webp' % n)).convert('RGB'))


def load_clean(n):
    """his clean plate aligned onto the reference frame; the clean set is a few px larger, so the
    offset is found by matching the room rather than assumed."""
    p = os.path.join(PL, 'background_no_girl', '%02d.webp' % n)
    bg = np.asarray(Image.open(p).convert('RGB')).astype(np.int16)
    ref = np.asarray(Image.open(os.path.join(PL, 'reference', '%02d.webp' % n)).convert('RGB')).astype(np.int16)
    if bg.shape[:2] == ref.shape[:2]:
        return bg
    best = None
    for dy in range(0, bg.shape[0] - PH + 1):
        for dx in range(0, bg.shape[1] - PW + 1):
            d = float(np.abs(ref - bg[dy:dy + PH, dx:dx + PW]).mean())
            if best is None or d < best[0]:
                best = (d, dx, dy)
    _, dx, dy = best
    return bg[dy:dy + PH, dx:dx + PW]


def fill_holes(m):
    """a solid silhouette: her own colours match the clean plate in places (a blue pyjama on a blue
    curtain, the face under a shadow), and those matches punched holes that would tear when she
    breathes. Anything the outside cannot reach is hers."""
    inv = (1 - m).astype(np.uint8)
    ff = inv.copy()
    mask = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    holes = (ff != 2).astype(np.uint8)
    return np.clip(m + holes, 0, 1).astype(np.uint8)


def girl_mask(ref, clean, min_area=4000):
    d = np.abs(ref.astype(np.int16) - clean.astype(np.int16)).sum(2)
    m = (d > 90).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    blobs = [c for c in range(1, n) if st[c][4] >= min_area]
    if not blobs:
        raise SystemExit('no silhouette in this plate')
    blobs.sort(key=lambda c: st[c][3], reverse=True)
    out = np.zeros_like(m)
    for c in blobs[:1]:
        out[lab == c] = 1
    return fill_holes(out)


def build_silhouette(n):
    ref = load_plate(n)
    clean = load_clean(n)
    m = girl_mask(ref, clean)
    ys, xs = np.nonzero(m)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    a = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    layer = Image.fromarray(np.dstack([ref, np.asarray(a)]).astype(np.uint8), 'RGBA')
    pivot = ((box[0] + box[2]) / 2.0, float(box[3]))          # her feet
    # the hand that touches something: the leftmost point of her silhouette
    ly = int(np.median(np.nonzero(m[:, box[0]:box[0] + 6])[0]))
    pin = (float(box[0]) + 2.0, float(ly))
    return Image.fromarray(ref), layer, pivot, pin, box, m


def build_region(n, box, feather):
    ref = load_plate(n)
    h, w = ref.shape[:2]
    reg = Image.new('L', (w, h), 0)
    ImageDraw.Draw(reg).rectangle(box, fill=255)
    reg = reg.filter(ImageFilter.GaussianBlur(feather))
    layer = Image.fromarray(np.dstack([ref, np.asarray(reg)]).astype(np.uint8), 'RGBA')
    pivot = ((box[0] + box[2]) / 2.0, float(box[3]))           # bottom centre of the region
    return Image.fromarray(ref), layer, pivot, None, box, np.asarray(reg) > 128


# ---------------------------------------------------------------- the only motion
def transform(u, amp):
    breath = np.sin(2 * np.pi * 2 * u)
    sway = np.sin(2 * np.pi * 1 * u)
    return (1.0 + BREATH * amp * breath, np.radians(SWAY_DEG * amp * sway), -RISE * amp * breath)


def warp(layer, pivot, scale, theta, dy, pin=None, r0=22, r1=95):
    """breath about the pivot; with a pin, the motion fades to nothing at the pinned point and back
    to full away from it, so the hand stays on the glass while the body breathes"""
    W, H = layer.size
    a = np.asarray(layer)
    ys, xs = np.nonzero(a[..., 3])
    x0, x1 = max(0, xs.min() - 4), min(W, xs.max() + 5)
    y0, y1 = max(0, ys.min() - 4), min(H, ys.max() + 5)
    sub = a[y0:y1, x0:x1]
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], np.float32)
    A = (scale * R).astype(np.float32)
    px, py = pivot
    t = np.array([px, py], np.float32) - A @ np.array([px, py], np.float32) + np.array([0.0, dy], np.float32)
    dx = (A[0, 0] - 1) * X + A[0, 1] * Y + t[0]
    dyf = A[1, 0] * X + (A[1, 1] - 1) * Y + t[1]
    if pin is not None:
        d = np.hypot(X - pin[0], Y - pin[1])
        wgt = np.clip((d - r0) / float(r1 - r0), 0.0, 1.0)
        wgt = wgt * wgt * (3 - 2 * wgt)
        dx *= wgt
        dyf *= wgt
    # the displacement is worked out in plate coordinates; the remap map must be in the sub-image's
    mapx = ((X - dx) - x0).astype(np.float32)
    mapy = ((Y - dyf) - y0).astype(np.float32)
    out = cv2.remap(sub, mapx, mapy, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    full = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    full.paste(Image.fromarray(out, 'RGBA'), (x0, y0))
    return full


# ---------------------------------------------------------------- his mouth, same recipe as sample A
def envelope(t0, t1):
    import subprocess as sp
    p = sp.run([FF, '-v', 'error', '-ss', '%.4f' % t0, '-t', '%.4f' % (t1 - t0), '-i', MASTER,
                '-vn', '-ac', '1', '-ar', '22050', '-f', 'wav', '-'], capture_output=True)
    import io
    w = wave.open(io.BytesIO(p.stdout)); sr = w.getframerate()
    wav = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    hop = int(sr / FPS)
    n = max(1, int((t1 - t0) * FPS))
    rms = np.array([np.sqrt(np.mean(wav[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
    db = 20 * np.log10(rms + 1e-9)
    floor, top = np.percentile(db, 15), np.percentile(db, 92)
    v = np.clip((db - floor - 2.0) / max(1.0, top - floor - 2.0), 0.0, 1.0) ** 0.8
    out = np.zeros_like(v)
    prev = 0.0
    for i, x in enumerate(v):
        k = 0.55 if x > prev else 0.22
        prev = prev + (x - prev) * k
        out[i] = prev
    return out


def mouth_layer(mw, oh, open_amt, closed='oval'):
    """His mouth weight: as wide as the mouth he drew on that plate at every point of the envelope,
    a small closed oval at rest, and the only thing that changes across the envelope is height."""
    S = 4
    rest_h = 18.0 * mw / 70.0
    W = int(round(mw * 1.7 * S))
    H = int(round(max(oh, rest_h) * 2.6 * S))
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx, cy = W / 2.0, H / 2.0
    lw = max(2, int(round(3.4 * S)))
    half = mw / 2.0 * S
    if open_amt < 0.06:
        hh = rest_h / 2.0 * S
        if closed == 'oval':
            d.ellipse([cx - half, cy - hh, cx + half, cy + hh], fill=MOUTH_DARK + (255,),
                      outline=INK + (255,), width=lw)
        else:
            d.line([(cx - half, cy), (cx + half, cy)], fill=INK + (255,), width=lw)
    else:
        hgt = (rest_h + (oh - rest_h) * open_amt) * S
        top, bot = cy - hgt / 2.0, cy + hgt / 2.0
        d.chord([cx - half, top, cx + half, bot], 0, 180, fill=MOUTH_DARK + (255,),
                outline=INK + (255,), width=lw)
        d.chord([cx - half * 0.80, top + (bot - top) * 0.06, cx + half * 0.80, top + (bot - top) * 0.52],
                0, 180, fill=MOUTH_DEEP + (255,))
    return im.resize((int(W / S), int(H / S)), Image.LANCZOS)


def clear_mouth(img, plate):
    """his drawn wedge back to the cheek's own skin, sampled from a ring round the patch"""
    p = PATCH[plate]
    arr = np.asarray(img.convert('RGB')).astype(int)
    pm = Image.new('L', img.size, 0)
    ImageDraw.Draw(pm).polygon(p['clear'], fill=255)
    pma = np.asarray(pm)
    ring = np.asarray(pm.filter(ImageFilter.MaxFilter(21)))
    band = (ring > 0) & (pma == 0) & (arr.max(2) > 120)
    skin = tuple(int(v) for v in np.median(arr[band], axis=0)) if band.any() else (232, 224, 218)
    mask = pm.filter(ImageFilter.GaussianBlur(2))
    return Image.composite(Image.new('RGB', img.size, skin), img.convert('RGB'), mask)


# ---------------------------------------------------------------- camera, same as the film
def ease(t):
    return t * t * (3 - 2 * t)


def crop_for(t, move, cx=0.5, cy=0.5):
    u = ease(min(1.0, max(0.0, t)))
    if move == 'detail':
        s = 1.45 + 0.04 * u
    elif move == 'in':
        s = 1.0 + AMP * u
    elif move == 'settle':
        s = 1.0 + AMP * (1.0 - u)
    else:
        s = 1.0 + AMP * 0.6
    w, h = PW / s, PH / s
    ccx, ccy = cx * PW, cy * PH
    if move == 'left':
        ccx = ccx + (0.5 - u) * 0.05 * PW
    elif move == 'right':
        ccx = ccx - (0.5 - u) * 0.05 * PW
    x0 = min(max(0.0, ccx - w / 2.0), PW - w)
    y0 = min(max(0.0, ccy - h / 2.0), PH - h)
    return x0, y0, x0 + w, y0 + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', type=int, default=5)
    ap.add_argument('--start', type=float, default=12.208333333)
    ap.add_argument('--dur', type=float, default=8.375)
    ap.add_argument('--move', default='right')
    ap.add_argument('--cx', type=float, default=0.5)
    ap.add_argument('--cy', type=float, default=0.5)
    ap.add_argument('--amp', type=float, default=1.0)
    ap.add_argument('--pin', default='auto')      # 'auto', 'none' or 'x,y'
    ap.add_argument('--mode', default='silhouette', choices=['silhouette', 'region'])
    ap.add_argument('--box', default=None)        # x0,y0,x1,y1 for region mode
    ap.add_argument('--feather', type=float, default=60.0)
    ap.add_argument('--mouth', action='store_true')
    ap.add_argument('--closed-line', dest='closed_line', action='store_true')
    ap.add_argument('--name', default=None)
    ap.add_argument('--still', action='store_true')
    ap.add_argument('--no-audio', action='store_true')
    a = ap.parse_args()

    if a.mode == 'silhouette':
        bg, layer, pivot, pin_auto, box, m = build_silhouette(a.plate)
    else:
        bx = tuple(int(v) for v in a.box.split(',')) if a.box else (300, 60, 1750, 1152)
        bg, layer, pivot, pin_auto, box, m = build_region(a.plate, bx, a.feather)

    pin = None
    if a.pin == 'auto' and pin_auto is not None:
        pin = pin_auto
    elif a.pin not in ('auto', 'none'):
        pin = tuple(float(v) for v in a.pin.split(','))

    if a.mouth and a.plate in PATCH:
        cleared = clear_mouth(bg, a.plate)
        bg = cleared
        la = np.asarray(layer).copy()
        ca = np.asarray(cleared)
        sel = la[..., 3] > 0
        la[..., :3] = np.where(sel[..., None], ca, la[..., :3])
        layer = Image.fromarray(la, 'RGBA')
        env = envelope(a.start, a.start + a.dur)
    else:
        env = None

    print('plate %02d %s: box %s, pivot (feet) %s, pin %s, amp %.1f' %
          (a.plate, a.mode, box, tuple(round(v) for v in pivot),
           None if pin is None else tuple(round(v) for v in pin), a.amp))
    nf = int(round(a.dur * FPS))
    name = a.name or ('living_plate%02d' % a.plate)
    os.makedirs(OUT, exist_ok=True)

    def frame(i):
        scale, theta, dy = transform(i / max(1, nf - 1), a.amp)
        lay = layer
        if env is not None:
            # the mouth is part of his face, so it is drawn on before the warp and moves with it
            ml = mouth_layer(PATCH[a.plate]['mw'], PATCH[a.plate]['oh'], float(env[min(i, len(env) - 1)]),
                             'line' if a.closed_line else 'oval')
            px = int(PATCH[a.plate]['c'][0] - ml.size[0] / 2.0)
            py = int(PATCH[a.plate]['c'][1] - ml.size[1] / 2.0)
            lay = layer.copy()
            lay.alpha_composite(ml, (px, py))
        if i:
            lay = warp(lay, pivot, scale, theta, dy, pin)
        base = bg.convert('RGBA').copy()
        base.alpha_composite(lay)
        box_c = crop_for(i / max(1, nf - 1), a.move, a.cx, a.cy)
        return base.convert('RGB').resize((OW, OH), Image.BICUBIC, box=tuple(int(round(v)) for v in box_c))

    if a.still:
        for tag, i in (('first', 0), ('peak', max(1, nf // 8))):
            frame(i).save(os.path.join(OUT, '%s_%s.png' % (name, tag)))
            print('wrote', os.path.join(OUT, '%s_%s.png' % (name, tag)))
        return

    silent = os.path.join(OUT, name + '_silent.mp4')
    p = subprocess.Popen([FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (OW, OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                          '-pix_fmt', 'yuv420p', silent], stdin=subprocess.PIPE)
    for i in range(nf):
        p.stdin.write(np.asarray(frame(i), np.uint8).tobytes())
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
