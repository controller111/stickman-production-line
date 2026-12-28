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
T_WALK_END = 2.6                 # she walks in, stops, and holds the last of scene 1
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
        head_layer(view, base).save(os.path.join(tmp, view + '_head.png'))
    headlib.DIR = tmp
    headlib._c.clear()
    for view in ('front', 'side', 'back'):
        c = CROP0[view]
        headlib.CROP[view] = (c[0] - PAD, c[1] - PAD, c[2], c[3])
    return tmp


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
    x0, ground = 470.0, 1700
    walk = []
    n1 = int(T_WALK1 * FPS)
    for i in range(n1):
        u = i / FPS
        walk_t = min(max(0.0, u - 0.6), T_WALK_END - 0.6)
        O = pose.at(mot, 'side', (walk_t / mot['period_s']) % 1.0) if 0.6 < u < T_WALK_END else pose.standing('side')
        x = x0 + px_s * walk_t
        img, a = Q.render_rgba(O)
        bg = bg_frame()
        Q.stamp(bg, img, a, x, ground)
        walk.append(bg)

    # scene 2: bust shot, fixed camera, the angry face comes up after half a second
    Q.HPX = 2000
    frames = {}
    for variant in ('neutral', 'angry'):
        tmp = install(variant)
        img, a = Q.render_rgba(pose.standing('front'))
        bg = bg_frame()
        Q.stamp(bg, img, a, W / 2, 2480)
        frames[variant] = bg
        shutil.rmtree(tmp)

    tmpv = os.path.join(OUT, '_test10.mp4')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                          '-pix_fmt', 'yuv420p', tmpv], stdin=subprocess.PIPE)
    for i in range(n1):
        p.stdin.write(walk[i][:, :, ::-1].tobytes())
    for i in range(int(T_WALK1 * FPS), 10 * FPS):
        v = 'neutral' if i < int(T_WALK1 * FPS) + 12 else 'angry'
        p.stdin.write(frames[v][:, :, ::-1].tobytes())
    p.stdin.close(); p.wait()
    out = os.path.join(OUT, 'test_film_10s.mp4')
    os.replace(tmpv, out)
    for name, im in (('test_film_scene1.png', walk[len(walk) // 2]),
                     ('test_film_scene2_angry.png', frames['angry'])):
        cv2.imwrite(os.path.join(OUT, name), im[:, :, ::-1])
    print('wrote', out, os.path.getsize(out))


if __name__ == '__main__':
    main()
