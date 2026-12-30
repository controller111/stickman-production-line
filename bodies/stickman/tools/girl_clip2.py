"""Make the still room move: television light, her body as a block, dust, camera push.

The facial work (blink, mouth) stays, but it is a few pixels at shot size; what carries a shot is
light moving on the room and on her, her drawn figure drifting a couple of pixels, and a handful
of motes in the beam. Nothing is redrawn: her body moves as one block, the way a held drawing does.

    python3 girl_clip2.py --plate 04 --seconds 3 --out /downloads/girl_clip04b.mp4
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
from girl_clip import mouth_shape

FFMPEG = '/opt/instinct/media/bin/ffmpeg'


def light_field(shape, centre, sigma):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d2 = ((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2)
    return np.exp(-d2 / (2.0 * sigma * sigma)).astype(np.float32)


def brightest_point(ref):
    small = cv2.resize(ref.astype(np.float32).mean(2), (32, 18), interpolation=cv2.INTER_AREA)
    iy, ix = np.unravel_index(int(np.argmax(small)), small.shape)
    return (float(ix + 0.5) * ref.shape[1] / 32.0, float(iy + 0.5) * ref.shape[0] / 18.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', default='04')
    ap.add_argument('--seconds', type=float, default=3.0)
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--out', default='/downloads/girl_clip04b.mp4')
    ap.add_argument('--zoom', type=float, default=0.06)
    ap.add_argument('--light', type=float, default=0.045, help='peak light swing, fraction')
    ap.add_argument('--drift', type=float, default=4.0, help='body drift, plate px')
    ap.add_argument('--motes', type=int, default=16)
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
    eye, mouth, lab = f['eye'], f['mouth'], f['lab']
    skin = tuple(int(v) for v in np.median(ref[fm], 0))
    face_bottom = f['face'][3]
    eye_col = tuple(int(v) for v in np.median(ref[lab == eye['i']], 0))
    mouth_col = tuple(int(v) for v in np.median(ref[lab == mouth['i']], 0))
    shut_st = GB.squashed((lab == eye['i']).astype(np.float32),
                          int(round(eye['w'] * 1.15)), max(2, int(round(eye['h'] * 0.2))), bow=1.6)
    ew, eh = shut_st.shape[1], shut_st.shape[0]
    ex = int(round(eye['cx'] - ew / 2)); ey = int(round(eye['cy'] - eh / 2))
    without_eye = GB.soft_fill(ref.copy(), lab, eye, skin)
    without_mouth = GB.soft_fill(ref.copy(), lab, mouth, skin)

    H, W = ref.shape[:2]
    lp = brightest_point(ref)
    fall = light_field((H, W), lp, sigma=0.75 * W)[..., None]
    print('light point %.0f,%.0f  face %.0f,%.0f' % (lp[0], lp[1], eye['cx'], eye['cy']))

    # her body as a block: a smooth pull that is the drift inside a disc around her and nothing
    # outside it, so the room stays exactly still
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gw = np.exp(-(((xx - eye['cx']) ** 2 + (yy - eye['cy']) ** 2) / (2.0 * 520.0 ** 2))).astype(np.float32)

    rng = np.random.default_rng(7)
    motes = [(rng.uniform(0.15, 0.75), rng.uniform(0.15, 0.9), rng.uniform(0.4, 1.0),
              rng.uniform(0.3, 0.9), rng.uniform(0, 6.28)) for _ in range(a.motes)]

    blinks = [float(v) for v in a.blinks.split(',') if v.strip()]
    n = int(round(a.seconds * a.fps))
    proc = subprocess.Popen([FFMPEG, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
                             '%dx%d' % (a.w, a.h), '-r', str(a.fps), '-i', '-',
                             '-c:v', 'libx264', '-preset', 'slow', '-crf', '21',
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for i in range(n):
        t = i / a.fps
        img = without_mouth.copy()
        s = np.sin(2 * np.pi * a.speak_hz * t)
        lvl = float(np.clip(s, 0, 1) ** 1.2)
        if lvl > 0.02:
            mh = int(round(mouth['h'] * (1.0 + lvl)))
            mw = int(round(mouth['w']))
            my = int(round(mouth['cy'] - mh / 2))
            if my + mh > face_bottom - 4:
                my = face_bottom - 4 - mh
            mx = int(round(mouth['cx'] - mw / 2))
            img = GB.put(img, mouth_shape(mw, mh), (mx, my, mx + mw, my + mh), mouth_col, feather=0)
        else:
            img = ref.copy()
        for b in blinks:
            if b <= t < b + a.blink_len:
                img = GB.soft_fill(img, lab, eye, skin)
                img = GB.put(img, shut_st, (ex, ey, ex + ew, ey + eh), eye_col, feather=0)

        # her body drifts, slowly, as one block
        dx = a.drift * np.sin(2 * np.pi * 0.33 * t)
        dy = a.drift * 0.6 * np.sin(2 * np.pi * 0.47 * t + 1.1)
        mx = (xx - dx * gw).astype(np.float32)
        my_ = (yy - dy * gw).astype(np.float32)
        img = cv2.remap(img.astype(np.float32), mx, my_, interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)

        # television light: a few percent, strongest at the light and falling off across the room
        g = 1.0 + a.light * (0.75 * np.sin(2 * np.pi * 0.55 * t) +
                             0.35 * np.sin(2 * np.pi * 1.7 * t + 0.7))
        img = img * (1.0 + (g - 1.0) * fall)

        z = 1.0 + a.zoom * (t / max(1e-6, a.seconds))
        cw, ch = W / z, H / z
        x0 = (W - cw) / 2.0; y0 = (H - ch) / 2.0
        frame = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize(
            (a.w, a.h), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch)), np.float32)

        # dust in the beam, added at output size so the motes stay crisp
        for (ox, oy, rad, spd, ph) in motes:
            px = (ox + 0.012 * np.sin(2 * np.pi * 0.2 * t + ph)) * a.w
            py = (oy - spd * t / max(1e-6, a.seconds) * 0.22) * a.h
            r = max(0.8, rad * 1.6)
            x0i, x1i = int(max(0, px - 4 * r)), int(min(a.w, px + 4 * r + 1))
            y0i, y1i = int(max(0, py - 4 * r)), int(min(a.h, py + 4 * r + 1))
            if x1i <= x0i or y1i <= y0i:
                continue
            sy, sx = np.mgrid[y0i:y1i, x0i:x1i].astype(np.float32)
            d2 = (sx - px) ** 2 + (sy - py) ** 2
            blob = np.exp(-d2 / (2 * r * r))[..., None] * (0.16 * (0.6 + 0.4 * np.sin(t * 5 + ph)))
            frame[y0i:y1i, x0i:x1i] += blob * np.array([255.0, 235.0, 200.0], np.float32)
        proc.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()[-400:]
    proc.wait()
    if proc.returncode != 0:
        print(err)
        raise SystemExit('ffmpeg failed')
    print('wrote', a.out, os.path.getsize(a.out), 'bytes')


if __name__ == '__main__':
    main()
