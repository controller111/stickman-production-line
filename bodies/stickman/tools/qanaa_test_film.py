#!/usr/bin/env python3
"""Ten-second test film: Lara on the catalogue - one scene moving, one scene angry.

Vertical 1080x1920, fixed camera in both scenes, flat background, no captions. The body is the
engine's, the outfit is the one lara.json names, the head is the installed head layer with his wig
cut over it, and the angry face is row 2 column 1 of his expression sheet - his own brows, eyes and
mouth - put on the bare head at the slot the front face already uses.

The head layer the engine reads is swapped by pointing head.py at a temporary folder, so nothing in
characters/slim/head and nothing in stickman/ is edited. The canvas is padded so the wig can hang
past the head, and head.py's crop origin moves by the same padding so the chin pivot stays put.

    python tools/qanaa_test_film.py -> out/qanaa/test_film_10s.mp4
"""
import os, sys, json, shutil, subprocess, tempfile
import numpy as np, cv2
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qanaa_adopted_head as AH
import qanaa_hair
import qanaa_20s as Q
from stickman import pose, motion, head as headlib

OUT = os.path.join(ROOT, 'out', 'qanaa')
SHEET = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'face_sheet')
W, H = 1080, 1920
FPS = 24
PAD = 320
BG_COL = (246, 246, 248)          # flat, per the background rule: one colour, no baked light
T_WALK0, T_WALK1 = 0.0, 5.0
T_ANGRY = 5.0
T_WALK_END = 1.95                 # she walks in, stops, and holds the last of scene 1
ANGRY_CELL = 'front_r2c1'
CROP0 = {v: tuple(headlib.CROP[v]) for v in ('front', 'side', 'back')}
EYES_SLOT, EYES_W = (0.517, 0.570), 137.7      # the front eyes slot already in use


def angry_head():
    """the bare front head with his angry cell's brow, eyes and mouth on it"""
    idx = json.load(open(os.path.join(SHEET, 'index_raw.json')))
    cell = [c for c in idx['cells'] if c['cell'] == ANGRY_CELL][0]
    L = cell['layers']
    head = Image.open(os.path.join(AH.A, 'bare', 'front_head.png')).convert('RGBA')
    x0, y0, x1, y1 = AH.head_box('front')
    hw, hh = x1 - x0, y1 - y0
    eyes_c = (x0 + EYES_SLOT[0] * hw, y0 + EYES_SLOT[1] * hh)
    k = EYES_W / L['eyes']['ink'][0]
    ec = (L['eyes']['at'][0] + L['eyes']['ink'][0] / 2, L['eyes']['at'][1] + L['eyes']['ink'][1] / 2)
    cv = head.copy()
    for band in ('brow', 'eyes', 'mouth'):
        art = Image.open(os.path.join(SHEET, 'slices', L[band]['file'])).convert('RGBA')
        c = (L[band]['at'][0] + L[band]['ink'][0] / 2, L[band]['at'][1] + L[band]['ink'][1] / 2)
        width = L[band]['ink'][0] * k
        h_ = max(1, int(round(art.height * width / art.width)))
        art = art.resize((max(1, int(round(width))), h_), Image.LANCZOS)
        at = (int(round(eyes_c[0] + (c[0] - ec[0]) * k - art.width / 2)),
              int(round(eyes_c[1] + (c[1] - ec[1]) * k - art.height / 2)))
        cv.alpha_composite(art, at)
    return cv


def stamp_centred(bg, img, a, target_cx, y):
    """place the character so the whole drawn figure - ponytail included - is centred on target_cx"""
    ys, xs = np.nonzero(a)
    bx = (xs.min() + xs.max()) / 2.0
    stamp_small_shadow(bg, img, a, target_cx - (bx - img.shape[1] / 2.0), y)


def head_layer(view, base):
    """head plus wig on a padded canvas, and the crop shift that keeps the chin pivot in place"""
    x0, y0, x1, y1 = AH.head_box(view)
    cv = Image.new('RGBA', (base.width + 2 * PAD, base.height + 2 * PAD), (0, 0, 0, 0))
    cv.alpha_composite(base, (PAD, PAD))
    hair, dx, dy, trimmed = qanaa_hair.fit(view, x1 - x0, y1 - y0)
    cv.alpha_composite(hair, (PAD + x0 + int(round(dx)), PAD + y0 + int(round(dy))))
    return cv


def install(variant):
    """write the three head layers for this variant and point the engine at them"""
    tmp = tempfile.mkdtemp(prefix='lara_head_')
    for view in ('front', 'side', 'back'):
        base = Image.open(os.path.join(ROOT, 'characters', 'slim', 'head', view + '_head.png')).convert('RGBA')
        if view == 'front' and variant == 'angry':
            base = angry_head()
        if variant == 'blink' and view != 'back':
            base = AH.mounted(view, 'closed', blink=True)
        head_layer(view, base).save(os.path.join(tmp, view + '_head.png'))
    headlib.DIR = tmp
    headlib._c.clear()
    for view in ('front', 'side', 'back'):
        c = CROP0[view]
        headlib.CROP[view] = (c[0] - PAD, c[1] - PAD, c[2], c[3])
    return tmp


def stamp_small_shadow(bg, img, a, x, y):
    """Q.stamp's contact shadow is 0.30 of the character height wide, which runs off a 1080 frame
    at the edges; this draws the same shadow at 0.16 so it stays inside."""
    hpx, ss = Q.HPX, Q.SS
    px = int(round(x * ss - img.shape[1] / 2)); py = int(round(y * ss - img.shape[0] * 0.88))
    cx_, cy_ = int(round(x * ss)), int(round(y * ss + 3 * ss))
    rx_, ry_ = int(0.16 * hpx * ss), int(0.030 * hpx * ss)
    bx0, bx1 = max(0, cx_ - rx_ - 30), min(bg.shape[1], cx_ + rx_ + 30)
    by0, by1 = max(0, cy_ - ry_ - 30), min(bg.shape[0], cy_ + ry_ + 30)
    if bx1 > bx0 and by1 > by0:
        sh = np.zeros((by1 - by0, bx1 - bx0), np.float32)
        cv2.ellipse(sh, (cx_ - bx0, cy_ - by0), (rx_, ry_), 0, 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 7 * ss)
        roi = bg[by0:by1, bx0:bx1].astype(np.float32)
        bg[by0:by1, bx0:bx1] = np.clip(roi * (1 - 0.42 * sh[..., None]), 0, 255).astype(np.uint8)
    H_, W_ = img.shape[:2]
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(bg.shape[1], px + W_), min(bg.shape[0], py + H_)
    if x1 <= x0 or y1 <= y0: return
    sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
    al = (a[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
    bg[y0:y1, x0:x1] = (sub * al + bg[y0:y1, x0:x1] * (1 - al)).astype(np.uint8)


def bg_frame():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BG_COL
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    Q.SS = 1
    Q.OW, Q.OH = W, H
    Q.PYJ = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json')))
    ff = shutil.which('ffmpeg') or '/opt/instinct/media/bin/ffmpeg'

    neutral = install('neutral')
    mot = motion.load('walk_slow')
    Q.HPX = 1050
    px_s = Q.fit_speed(mot)
    print('walk %.0f px/s' % px_s)

    # scene 1: she walks across a flat room, camera fixed
    x0, ground = 455.0, 1700
    walk = []
    n1 = int(T_WALK1 * FPS)
    blink_tmp = install('blink')
    headlib.DIR = neutral; headlib._c.clear()
    settled = {}
    for i in range(n1):
        u = i / FPS
        walk_t = min(max(0.0, u - 0.6), T_WALK_END - 0.6)
        x = x0 + px_s * walk_t
        bg = bg_frame()
        blinking = 2.90 <= u <= 3.08 or 4.40 <= u <= 4.58
        if 0.6 < u < T_WALK_END:
            img, a = Q.render_rgba(pose.at(mot, 'side', (walk_t / mot['period_s']) % 1.0))
            stamp_small_shadow(bg, img, a, x, ground)
        else:
            O = dict(pose.standing('side'))
            O['head'] = O.get('head', 0.0) + (4.0 if 3.3 <= u <= 4.2 else 0.0)
            O['torso'] = O.get('torso', 0.0) + (2.5 if 2.2 <= u <= 2.8 else 0.0)
            key = (round(O['head'], 2), round(O['torso'], 2), blinking)
            if key not in settled:
                keep = neutral
                if blinking:
                    headlib.DIR = blink_tmp; headlib._c.clear()
                img, a = Q.render_rgba(O)
                if blinking:
                    headlib.DIR = keep; headlib._c.clear()
                settled[key] = (img, a)
            img, a = settled[key]
            stamp_small_shadow(bg, img, a, x, ground)
        walk.append(bg)
    shutil.rmtree(blink_tmp)

    # scene 2: bust shot, fixed camera, the angry face comes up after half a second
    Q.HPX = 1800
    frames = {}
    for variant in ('angry',):
        tmp = install(variant)
        img, a = Q.render_rgba(pose.standing('front'))
        bg = bg_frame()
        stamp_centred(bg, img, a, W / 2, 2480)
        frames[variant] = bg
        shutil.rmtree(tmp)

    tmpv = os.path.join(OUT, '_test10.mp4')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                          '-pix_fmt', 'yuv420p', tmpv], stdin=subprocess.PIPE)
    for i in range(n1):
        p.stdin.write(walk[i].tobytes())
    for i in range(int(T_WALK1 * FPS), 10 * FPS):
        p.stdin.write(frames['angry'].tobytes())
    p.stdin.close(); p.wait()
    out = os.path.join(OUT, 'test_film_10s.mp4')
    os.replace(tmpv, out)
    for name, im in (('test_film_scene1.png', walk[len(walk) // 2]),
                     ('test_film_scene2_angry.png', frames['angry'])):
        cv2.imwrite(os.path.join(OUT, name), im[:, :, ::-1])
    print('wrote', out, os.path.getsize(out))


if __name__ == '__main__':
    main()
