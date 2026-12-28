#!/usr/bin/env python3
"""Sample B: the girl walking away down the clean hallway, at the scale she has in his plate.

His plate 19 has her small, walking away from camera up the long corridor while the boy opens the
door. The clean background 19 has the girl taken out (the boy stays), so the rigged girl is drawn
back on it with the back-view walk track, starting where he drew her and shrinking as she goes up
the corridor. Nothing else in the frame moves.
"""
import os, sys, json, subprocess
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import qanaa_20s as Q
import qanaa_girl_head_install as G
from stickman import pose, motion
from PIL import Image, ImageDraw

OUT = os.path.join(ROOT, 'out', 'qanaa')
BG = os.path.join(Q.ROOT, '..', '..', 'films', 'qanaa', 'plates', 'background_no_girl', '19.webp')
FPS = 24
DUR = 9.05
SS = Q.SS
X0, Y0 = 540.0, 730.0      # her feet where he drew her in plate 19 (x306..414, y269..487 @1280)
X1, Y1 = 566.0, 636.0      # and where they get to, walking away up the corridor
H0, H1 = 327.0, 268.0      # her total height on the plate at the start and at the end (1920 space)
PERIOD = 1.0               # his 120 steps a minute: two steps a second, two steps a cycle
BODY_W = 1.55             # his pyjamas are wide: body width against ours
CHIBI = 0.283              # head 62 px of 219 total, measured on the girl in his plate 19


def chibi(img, a):
    """his chibi build: the head is half her total height, so the body under the neck is shortened"""
    ys, xs = np.nonzero(a > 40)
    if not len(ys):
        return img, a
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    img, a = img[y0:y1, x0:x1], a[y0:y1, x0:x1]
    wid = (a > 40).sum(1)
    lo, hi = int(0.16 * len(wid)), int(0.62 * len(wid))
    neck = lo + int(np.argmin(wid[lo:hi]))
    head = neck
    body = len(wid) - neck
    want = int(round(head * (1.0 - CHIBI) / CHIBI))
    if body < 4 or want < 8:
        return img, a
    # his girl's body is baggy pyjamas as wide as her head, not a stick: widen and shorten it
    bw = int(round(img.shape[1] * BODY_W))
    bimg = cv2.resize(img[neck:], (bw, want), interpolation=cv2.INTER_AREA)
    ba = cv2.resize(a[neck:], (bw, want), interpolation=cv2.INTER_AREA)
    pad = (bw - img.shape[1]) // 2
    head = np.zeros((neck, bw, img.shape[2]), img.dtype)
    ha = np.zeros((neck, bw), a.dtype)
    head[:, pad:pad + img.shape[1]] = img[:neck]
    ha[:, pad:pad + img.shape[1]] = a[:neck]
    return np.vstack([head, bimg]), np.vstack([ha, ba])


def stamp_feet(bg, img, a, x, y, height):
    """place her so the lowest drawn pixel is exactly on his floor line, at the height he drew"""
    ys, xs = np.nonzero(a > 40)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    img, a = img[y0:y1, x0:x1], a[y0:y1, x0:x1]
    h = max(1, int(round(height * SS)))
    w = max(1, int(round(img.shape[1] * h / float(img.shape[0]))))
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    px = int(round(x * SS - w / 2.0)); py = int(round(y * SS - h))
    cx_, cy_ = int(round(x * SS)), int(round(y * SS))
    rx_, ry_ = int(0.30 * h * 0.6), int(0.030 * h)
    bx0, bx1 = max(0, cx_ - rx_ - 30), min(bg.shape[1], cx_ + rx_ + 30)
    by0, by1 = max(0, cy_ - ry_ - 30), min(bg.shape[0], cy_ + ry_ + 30)
    if bx1 > bx0 and by1 > by0:
        sh = np.zeros((by1 - by0, bx1 - bx0), np.float32)
        cv2.ellipse(sh, (cx_ - bx0, cy_ - by0), (rx_, ry_), 0, 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 6 * SS)
        roi = bg[by0:by1, bx0:bx1].astype(np.float32)
        bg[by0:by1, bx0:bx1] = np.clip(roi * (1 - 0.45 * sh[..., None]), 0, 255).astype(np.uint8)
    H_, W_ = img.shape[:2]
    x0i, y0i = max(0, px), max(0, py)
    x1i, y1i = min(bg.shape[1], px + W_), min(bg.shape[0], py + H_)
    if x1i > x0i and y1i > y0i:
        sub = img[y0i - py:y1i - py, x0i - px:x1i - px].astype(np.float32)
        sa = (a[y0i - py:y1i - py, x0i - px:x1i - px].astype(np.float32) / 255.0)[..., None]
        roi = bg[y0i:y1i, x0i:x1i].astype(np.float32)
        bg[y0i:y1i, x0i:x1i] = np.clip(sub * sa + roi * (1 - sa), 0, 255).astype(np.uint8)


def main():
    G.apply(Q.headlib)
    bg0 = Q.cover(BG)
    mot = motion.load('walk_slow')
    ff = '/opt/instinct/media/bin/ffmpeg'
    n = int(round(DUR * FPS))
    tmp = os.path.join(OUT, 'sample_B_hallway_silent.mp4')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (Q.OW, Q.OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', tmp],
                         stdin=subprocess.PIPE)
    cache = {}
    for i in range(n):
        u = i / float(max(1, n - 1))
        x = X0 + (X1 - X0) * u
        y = Y0 + (Y1 - Y0) * u
        hgt = H0 + (H1 - H0) * u
        ph = ((i / FPS) / PERIOD) % 1.0
        key = int(round(ph * 24)) % 24
        if key not in cache:
            O = pose.at(mot, 'back', ph)
            cache[key] = chibi(*Q.render_rgba(O))
        img, a = cache[key]
        bg = bg0.copy()
        stamp_feet(bg, img, a, x, y, hgt)
        fr = bg if bg.shape[1] == Q.OW else cv2.resize(bg, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)
        p.stdin.write(fr.astype(np.uint8).tobytes())
    p.stdin.close(); p.wait()
    print('wrote', tmp, n, 'frames')


if __name__ == '__main__':
    main()
