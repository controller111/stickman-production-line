#!/usr/bin/env python3
"""Thirty seconds of him: his ready head on the engine's body, driven by the engine's own
movement files. The head is mounted by expression - om_mount does the mounting, this film is
its first caller. The mouth and the blink are parameters of the same mount, so a shot says
which expression he wears and whether he is talking, never where a pixel goes.

    python tools/om_film_30s.py --from 0 --to 180 --out /tmp/om/seg0.mp4
"""
import argparse
import json
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import om_mount as M
import qanaa_test_film as F
import qanaa_20s as Q
from stickman import pose, motion, head as headlib

INSTALL = F.INSTALL
PAD = F.PAD
CROP0 = {v: tuple(headlib.CROP[v]) for v in ('front', 'side', 'back')}
FPS = 24
W, H = F.W, F.H
AUDIO = os.path.join(ROOT, 'motions', 'audio', 'speech_ar.wav')
PLATE = os.path.join(REPO, 'films', 'qanaa', 'plates', 'background_no_girl', '22.webp')
OUTFIT = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json'), encoding='utf-8'))
OUTFIT['puffy'] = True

# one entry per beat: (start s, end s, movement, view, expression, how it is placed)
SHOTS = [
    (0.0, 4.0, 'walk', 'front', 'neutral', 'approach'),
    (4.0, 7.5, 'walk_slow', 'side', 'happy', 'side'),
    (7.5, 10.0, 'jump', 'front', 'shock', 'jump'),
    (10.0, 13.5, 'run', 'side', 'angry', 'run'),
    (13.5, 17.0, 'walk_slow', 'side', 'sad', 'back'),
    (17.0, 20.0, 'flight', 'side', 'laugh', 'fly'),
    (20.0, 24.0, 'stand', 'front', 'neutral', 'set'),
    (24.0, 27.0, 'stand', 'front', 'angry', 'flat'),
    (27.0, 30.0, 'stand', 'front', 'happy', 'flat'),
]
BLINKS = [(2.30, 2.55), (6.40, 6.65), (12.20, 12.45), (18.60, 18.85), (22.40, 22.65), (28.30, 28.60)]


def envelope():
    """his speech, frame by frame: the mouth is open where the narration is loud"""
    w = wave.open(AUDIO, 'rb')
    sr, n = w.getframerate(), w.getnframes()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if w.getnchannels() > 1:
        a = a.reshape(-1, w.getnchannels()).mean(1)
    w.close()
    win = sr // FPS
    env = []
    for i in range(int(np.ceil(len(a) / float(win)))):
        s = a[i * win:(i + 1) * win]
        env.append(float(np.sqrt((s ** 2).mean())) if len(s) else 0.0)
    peak = max(env) or 1.0
    env = [v / peak for v in env]
    out, held = [], 0
    for v in env:
        on = v > 0.16
        if on:
            held = 2
        elif held > 0:
            held -= 1
            on = True
        out.append(on)
    return out


def install(view, expr, mouth, blink):
    """write this expression's head where head.py reads it, padded so the chin pivot holds"""
    base = M.mount(expr, view, mouth=mouth, blink=blink)
    cv = Image.new('RGBA', (base.width + 2 * PAD, base.height + 2 * PAD), (0, 0, 0, 0))
    cv.alpha_composite(base, (PAD, PAD))
    cv.save(os.path.join(INSTALL, view + '_head.png'))
    headlib._c.clear()
    c = CROP0[view]
    headlib.CROP[view] = (c[0] - PAD, c[1] - PAD, c[2], c[3])


def blank_layers():
    """his head carries its own hair and its own mouth: the engine's wig and mouth layers are
    emptied for this film, never deleted, and restored by restore()"""
    for nm in ('front_hair.png', 'side_hair.png', 'back_hair.png',
               'front_mouth_closed.png', 'front_mouth_half.png', 'front_mouth_open.png',
               'side_mouth_closed.png', 'side_mouth_half.png', 'side_mouth_open.png'):
        p = os.path.join(INSTALL, nm)
        if not os.path.exists(p):
            continue
        im = Image.open(p)
        # the mouth layer is composited straight onto the padded head canvas, so it carries the
        # same padding; the hair layers are drawn on their own and keep their own size
        if '_mouth_' in nm:
            # the mouth layer is composited straight onto the padded head canvas: blank it at
            # exactly that size, so re-running the film never pads it twice
            Image.new('RGBA', (M.CANVAS[0] + 2 * PAD, M.CANVAS[1] + 2 * PAD), (0, 0, 0, 0)).save(p)
        else:
            Image.new('RGBA', im.size, (0, 0, 0, 0)).save(p)
    headlib._c.clear()


def restore(saved):
    # every installed layer goes back byte for byte as it was found, so a run of this film
    # leaves the line's own head exactly where it was
    for p, im in saved.items():
        im.save(p)
    for view in ('front', 'side', 'back'):
        headlib.CROP[view] = CROP0[view]
    headlib._c.clear()


def plate_bg():
    im = Image.open(PLATE).convert('RGB')
    k = max(W / im.width, H / im.height)
    im = im.resize((int(round(im.width * k)), int(round(im.height * k))), Image.LANCZOS)
    x0 = (im.width - W) // 2
    y0 = im.height - H
    return np.array(im.crop((x0, y0, x0 + W, y0 + H)))


def place(bg, img, a, x, y, s=1.0):
    """lay the character with its feet at (x, y), scaled about the feet, with a soft shadow"""
    if s != 1.0:
        nw, nh = max(1, int(round(img.shape[1] * s))), max(1, int(round(img.shape[0] * s)))
        img = np.array(Image.fromarray(img).resize((nw, nh), Image.LANCZOS))
        a = np.array(Image.fromarray(a).resize((nw, nh), Image.LANCZOS))
    h_, w_ = img.shape[:2]
    px = int(round(x - w_ / 2.0))
    py = int(round(y - h_ * 0.88))
    rxx, ryy = int(0.16 * Q.HPX * s), int(0.030 * Q.HPX * s)
    bx0, bx1 = max(0, px + w_ // 2 - rxx - 40), min(bg.shape[1], px + w_ // 2 + rxx + 40)
    by0, by1 = max(0, int(y) - ryy - 40), min(bg.shape[0], int(y) + ryy + 40)
    if bx1 > bx0 and by1 > by0:
        yy, xx = np.mgrid[by0:by1, bx0:bx1]
        d = (((xx - (px + w_ // 2)) / float(max(1, rxx))) ** 2 +
             ((yy - y) / float(max(1, ryy))) ** 2)
        sh = np.clip(1.0 - d, 0, 1) ** 0.5
        roi = bg[by0:by1, bx0:bx1].astype(np.float32)
        bg[by0:by1, bx0:bx1] = np.clip(roi * (1 - 0.42 * sh[..., None]), 0, 255).astype(np.uint8)
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(bg.shape[1], px + w_), min(bg.shape[0], py + h_)
    if x1 <= x0 or y1 <= y0:
        return
    sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
    al = (a[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
    bg[y0:y1, x0:x1] = (sub * al + bg[y0:y1, x0:x1] * (1 - al)).astype(np.uint8)


def shot_at(t):
    for s in SHOTS:
        if s[0] <= t < s[1]:
            return s
    return SHOTS[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from', dest='f0', type=int, default=0)
    ap.add_argument('--to', dest='f1', type=int, default=720)
    ap.add_argument('--out', dest='out', required=True)
    ap.add_argument('--still', dest='still', default=None)
    args = ap.parse_args()

    Q.SS = 1
    Q.OW, Q.OH = W, H
    Q.HPX = 1150
    Q.PYJ = OUTFIT

    saved = {}
    for nm in ('front_hair.png', 'side_hair.png', 'back_hair.png', 'front_head.png', 'side_head.png',
               'back_head.png', 'front_mouth_closed.png', 'front_mouth_half.png', 'front_mouth_open.png',
               'side_mouth_closed.png', 'side_mouth_half.png', 'side_mouth_open.png'):
        p = os.path.join(INSTALL, nm)
        if os.path.exists(p):
            saved[p] = Image.open(p).convert('RGBA')
    blank_layers()

    env = envelope()
    plate = plate_bg()
    mot = {k: motion.load(k) for k in ('walk', 'walk_slow', 'run', 'jump', 'flight')}
    spd = Q.fit_speed(mot['walk_slow'])

    ff = '/opt/instinct/media/bin/ffmpeg'
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                          '-pix_fmt', 'yuv420p', args.out], stdin=subprocess.PIPE)
    cur = None
    stills = {}
    for i in range(args.f0, args.f1):
        t = i / float(FPS)
        t0, t1, mv, view, expr, how = shot_at(t)
        u = t - t0
        blink = any(a <= t <= b for a, b in BLINKS)
        talking = how != 'jump' and i < len(env) and env[i]
        mouth = 'open' if talking else 'closed'
        key = (view, expr, mouth, blink)
        if key != cur:
            install(view, expr, mouth, blink)
            cur = key
        if mv == 'stand':
            O = dict(pose.standing(view))
            O['torso'] = O.get('torso', 0.0) + 1.8 * np.sin(2 * np.pi * t / 2.6)
            O['head'] = O.get('head', 0.0) + 1.6 * np.sin(2 * np.pi * t / 3.1 + 0.4)
        elif mv == 'jump':
            O = pose.at(mot['jump'], view, (u * FPS / float(mot['jump']['frames'])) % 1.0)
        else:
            O = pose.at(mot[mv], view, (u / mot[mv]['period_s']) % 1.0)
        img, a = Q.render_rgba(O, tint=False)
        if how == 'set':
            bg = plate.copy()
            place(bg, img, a, W / 2, 1683, s=0.86)
        elif how == 'approach':
            p_ = min(1.0, u / max(0.001, (t1 - t0)))
            place(bg := F.bg_frame(), img, a, W / 2, 1900, s=1.05 + 0.33 * p_)
        elif how == 'back':
            place(bg := F.bg_frame(), img, a, 780 - spd * 0.55 * u, 1880, s=1.1)
        elif how == 'run':
            # the front rig carries no forward stride (the foot only lifts and swings in depth),
            # so running is shown in profile where the stride is real
            place(bg := F.bg_frame(), img, a, 180 + 150 * u, 1880, s=1.0)
        elif how == 'fly':
            # his flying pose is horizontal: give it the middle of the frame and a smaller body,
            # or the feet leave the picture
            place(bg := F.bg_frame(), img, a, 330 + 30 * u, 1620, s=0.78)
        elif how == 'side':
            place(bg := F.bg_frame(), img, a, 300 + spd * 0.55 * u, 1880, s=1.1)
        else:
            place(bg := F.bg_frame(), img, a, W / 2, 1880, s=0.95 if how == 'jump' else 1.1)
        p.stdin.write(bg.tobytes())
        if args.still is not None and i == int(round(float(args.still) * FPS)):
            stills[i] = bg
    p.stdin.close()
    p.wait()
    for i, bg in stills.items():
        Image.fromarray(bg).save('/downloads/om_still_%03d.png' % i)
    restore(saved)
    print('wrote', args.out, os.path.getsize(args.out))


if __name__ == '__main__':
    main()
