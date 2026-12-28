#!/usr/bin/env python3
"""A drawn hand layer over the engine's mitten.

The engine draws one blob for the hand (GLOVE in stickman/draw.py). This module draws a hand with
four fingers and a thumb on top of it, in the same skin, ink and canvas transform, so the hand reads
as a hand without touching any engine file. `hands=False` renders exactly what the engine gives.

    python tools/qanaa_hands.py            -> out/qanaa/hands_compare.mp4 (engine | layer, side by side)
"""
import os, sys, json, math, shutil, subprocess
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import qanaa_20s as Q
from stickman import draw, pose, motion
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(Q.ROOT, 'out', 'qanaa')
FPS = 24


HAND = [(-0.019, 0.004), (0.019, 0.004), (0.021, -0.030), (0.020, -0.062), (0.013, -0.064),
        (0.012, -0.056), (0.007, -0.068), (0.000, -0.070), (-0.001, -0.060), (-0.007, -0.069),
        (-0.014, -0.066), (-0.014, -0.056), (-0.020, -0.058), (-0.021, -0.030),
        (-0.025, -0.026), (-0.036, -0.034), (-0.038, -0.042), (-0.028, -0.043), (-0.022, -0.038)]
SEPS = [((0.0125, -0.050), (0.0125, -0.058)), ((0.0005, -0.050), (0.0005, -0.060)),
        ((-0.0135, -0.050), (-0.0135, -0.056))]


def hand(c, O, t, pose_name='relaxed'):
    ang = O.get('hand_' + t)
    if ang is None:
        v = O['wrist_' + t] - O['elbow_' + t]
        ang = math.degrees(math.atan2(v[0], -v[1]))
    flip = -O['sign_' + t]
    w = O['wrist_' + t]
    S = 0.66 if pose_name == 'relaxed' else 0.70
    P = lambda pts: draw.place(np.asarray(pts, float) * S, w, ang, flip)
    c.poly(P(HAND), draw.SKIN)
    for a, b in SEPS:
        c.line([P([a])[0], P([b])[0]], draw.INK, 0.0045 * S)


def render_rgba(O, hands=True, mouth='closed', tint=True):
    w, h = int(Q.HPX * Q.SS * 1.9), int(Q.HPX * Q.SS * 1.45)
    img = np.full((h, w, 3), (255, 0, 255), np.uint8)
    draw.character(img, O, Q.PYJ, (w / 2, h * 0.88), Q.HPX * Q.SS, mouth)
    if hands:
        c = draw.Canvas(img, np.array((w / 2, h * 0.88), float), Q.HPX * Q.SS)
        for t in 'ab':
            hand(c, O, t)
    f0 = img.astype(np.float32)
    d = np.clip(np.minimum(f0[..., 0], f0[..., 2]) - f0[..., 1], 0, 255)
    a = 1.0 - d / 255.0
    rgb = (f0 - (1 - a)[..., None] * np.array([255, 0, 255], np.float32)) / np.maximum(a, 0.08)[..., None]
    img = np.clip(rgb, 0, 255).astype(np.uint8)
    a = (a * 255).astype(np.uint8)
    f = img.astype(np.float32) * (np.array([0.74, 0.82, 0.97], np.float32) if tint else 1.0)
    ys, xs = np.nonzero(a)
    if len(xs) and tint:
        x0, x1 = xs.min(), xs.max(); ww = max(1, x1 - x0)
        warm = np.clip(1.0 - (np.arange(img.shape[1]) - x0) / (0.22 * ww), 0, 1)[None, :, None]
        f = f + warm * np.array([26, 15, 5], np.float32)
    return np.clip(f, 0, 255).astype(np.uint8), a


def main():
    os.makedirs(OUT, exist_ok=True)
    Q.SS = 1; Q.OW, Q.OH = 1280, 720
    bg0 = Q.cover(os.path.join(Q.ROOT, '..', '..', 'films', 'qanaa', 'plates', 'background_no_girl', '04.webp'))
    mot = motion.load('walk_slow'); v = Q.fit_speed(mot)
    ff = shutil.which('ffmpeg') or '/opt/instinct/media/bin/ffmpeg'
    n = 96
    tmp = os.path.join(OUT, '_hands.mp4')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '820x520', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium',
                          '-crf', '18', '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 26)
    X0 = 520.0
    for i in range(n):
        t = i / FPS
        u = t
        O = pose.at(mot, 'side', (u / mot['period_s']) % 1.0)
        x = X0 + v * u
        panels = []
        for hands in (False, True):
            bg = bg0.copy()
            img, a = render_rgba(O, hands=hands)
            Q.stamp(bg, img, a, x, Q.GROUND)
            fr = bg if bg.shape[1] == Q.OW else cv2.resize(bg, (1280, 720), interpolation=cv2.INTER_AREA)
            crop = fr[240:660, int(x) - 190:int(x) + 190]
            crop = cv2.resize(crop, (380, 420), interpolation=cv2.INTER_LANCZOS4)
            panels.append(crop)
        frame = np.full((520, 820, 3), 24, np.uint8)
        frame[50:470, 20:400] = panels[0]
        frame[50:470, 420:800] = panels[1]
        pil = Image.fromarray(frame[..., ::-1])
        d = ImageDraw.Draw(pil)
        d.text((24, 12), 'engine hand', font=font, fill=(240, 240, 240))
        d.text((424, 12), 'drawn hand layer', font=font, fill=(240, 240, 240))
        p.stdin.write(np.asarray(pil)[:, :, ::-1].copy().tobytes())
    p.stdin.close(); p.wait()
    out = os.path.join(OUT, 'hands_compare.mp4')
    os.replace(tmp, out)
    print('wrote', out, '%.1fs' % (n / FPS))


if __name__ == '__main__':
    main()
