"""A clip of her alive: blink and speak, built only from his own marks on his own plate.

The shut eye is his eye squashed; the open mouth is rebuilt from his mouth's own ink as a
squared-corner opening - his width, a broad top curve, a tapering bottom, flat corners - so it
reads as an opening rather than a slot. Everything else in the frame is his drawing, and the
camera does the plate's own push in.

    python3 girl_clip.py --plate 04 --seconds 3 --out /downloads/girl_clip04.mp4
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import girl_feature as GF
import girl_blink as GB

FFMPEG = '/opt/instinct/media/bin/ffmpeg'


def mouth_shape(w, h, taper=0.38, n=4.0):
    """A squared-corner opening: broad across the top, tapering at the bottom, flat corners."""
    h = max(2, int(h)); w = max(2, int(w))
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ny = (yy - cy) / max(1e-6, cy)
    nx = (xx - cx) / max(1e-6, cx)
    half = np.where(ny < 0, 1.0, 1.0 - taper * np.power(np.clip(ny, 0, 1), 1.4))
    m = (np.abs(nx / np.maximum(half, 1e-6)) ** n + np.abs(ny) ** n) <= 1.0
    return m.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', default='04')
    ap.add_argument('--seconds', type=float, default=3.0)
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--out', default='/downloads/girl_clip04.mp4')
    ap.add_argument('--zoom', type=float, default=0.06, help='push in over the shot')
    ap.add_argument('--blinks', default='0.85,2.15')
    ap.add_argument('--blink-len', type=float, default=0.13)
    ap.add_argument('--speak-hz', type=float, default=2.2)
    ap.add_argument('--w', type=int, default=1280)
    ap.add_argument('--h', type=int, default=720)
    a = ap.parse_args()

    ref, cln = GF.load_plate(a.plate)
    fm = GF.face_mask(ref, cln)
    f, _ = GF.features(ref, fm)
    if f is None:
        raise SystemExit('features not clean on plate %s' % a.plate)
    eye, mouth = f['eye'], f['mouth']
    lab = f['lab']
    skin = tuple(int(v) for v in np.median(ref[fm], 0))
    face_bottom = f['face'][3]
    eye_col = tuple(int(v) for v in np.median(ref[lab == eye['i']], 0))
    mouth_col = tuple(int(v) for v in np.median(ref[lab == mouth['i']], 0))
    print('eye', eye['x'], eye['y'], eye['w'], eye['h'], eye_col)
    print('mouth', mouth['x'], mouth['y'], mouth['w'], mouth['h'], mouth_col)

    # the two marks, made once
    shut_st = GB.squashed((lab == eye['i']).astype(np.float32),
                          int(round(eye['w'] * 1.15)), max(2, int(round(eye['h'] * 0.2))), bow=1.6)
    ew, eh = shut_st.shape[1], shut_st.shape[0]
    ex = int(round(eye['cx'] - ew / 2)); ey = int(round(eye['cy'] - eh / 2))

    without_eye = GB.soft_fill(ref.copy(), lab, eye, skin)
    without_mouth = GB.soft_fill(ref.copy(), lab, mouth, skin)

    blinks = [float(v) for v in a.blinks.split(',') if v.strip()]
    H, W = ref.shape[:2]
    n = int(round(a.seconds * a.fps))
    proc = subprocess.Popen([FFMPEG, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
                             '%dx%d' % (a.w, a.h), '-r', str(a.fps), '-i', '-',
                             '-c:v', 'libx264', '-preset', 'slow', '-crf', '21',
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    for i in range(n):
        t = i / a.fps
        img = without_mouth.copy()
        # mouth: a speaking cycle, closed at the ends of each beat
        s = np.sin(2 * np.pi * a.speak_hz * t)
        lvl = float(np.clip(s, 0, 1) ** 1.2)
        if lvl > 0.02:
            mh = int(round(mouth['h'] * (1.0 + 1.0 * lvl)))
            mw = int(round(mouth['w']))
            my = int(round(mouth['cy'] - mh / 2))
            if my + mh > face_bottom - 4:
                my = face_bottom - 4 - mh
            mx = int(round(mouth['cx'] - mw / 2))
            st = mouth_shape(mw, mh)
            st = cv2.GaussianBlur(st, (3, 3), 0)
            img = GB.put(img, st, (mx, my, mx + mw, my + mh), mouth_col, feather=0)
        else:
            img = ref.copy()          # his own mouth, untouched
        # blink
        for b in blinks:
            if b <= t < b + a.blink_len:
                img = GB.soft_fill(img, lab, eye, skin)
                img = GB.put(img, shut_st, (ex, ey, ex + ew, ey + eh), eye_col, feather=0)
        # the plate's own push in, centred
        z = 1.0 + a.zoom * (t / max(1e-6, a.seconds))
        cw, ch = W / z, H / z
        x0 = (W - cw) / 2.0; y0 = (H - ch) / 2.0
        frame = Image.fromarray(img.astype(np.uint8)).resize((a.w, a.h), Image.LANCZOS,
                                                             box=(x0, y0, x0 + cw, y0 + ch))
        proc.stdin.write(np.asarray(frame, np.uint8).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()[-400:]
    proc.wait()
    if proc.returncode != 0:
        print(err)
        raise SystemExit('ffmpeg failed')
    print('wrote', a.out, os.path.getsize(a.out), 'bytes')


if __name__ == '__main__':
    main()
