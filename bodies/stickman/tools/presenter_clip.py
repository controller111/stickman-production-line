"""The presenter, filmed: his mouth on his own words, not on a clock.

His face is white, not skin-coloured, so the finder here looks for the largest bright, near-grey
mass instead of an orange one, then reads the marks inside it the same way. The mouth follows the
loudness of the voice track for the shot's own seconds, so it opens when he speaks and stays shut
when he does not.

    python3 presenter_clip.py --plate 15 --shot-start 36.4 --seconds 3 --out /downloads/presenter15.mp4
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
V6 = '/workspace/stickman-production-line/bodies/stickman/out/qanaa/qanaa_film_v6_voice.mp4'


def white_face(ref):
    R, G, B = ref[..., 0].astype(int), ref[..., 1].astype(int), ref[..., 2].astype(int)
    mx = np.maximum(np.maximum(R, G), B); mn = np.minimum(np.minimum(R, G), B)
    m = ((mn > 170) & ((mx - mn) < 38)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    return (lab == i)


def marks(ref, fm):
    """The dark marks inside the face, read off the face's own brightness."""
    ys, xs = np.nonzero(fm)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    fh, fw = y1 - y0 + 1, x1 - x0 + 1
    sub = slice(y0, y1 + 1), slice(x0, x1 + 1)
    lum = ref[..., :3].astype(np.float32).mean(2)[sub]
    tone = float(np.median(lum[fm[sub]]))
    P = 10
    pad = np.zeros((fh + 2 * P, fw + 2 * P), np.uint8)
    pad[P:P + fh, P:P + fw] = fm[sub]
    pad = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))
    dist = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[P:P + fh, P:P + fw]
    ink = ((lum < 0.62 * tone) & (dist >= 2.0)).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 40:
            continue
        if w > 0.8 * fw or h > 0.8 * fh:
            continue
        out.append(dict(i=i, x=int(x + x0), y=int(y + y0), w=int(w), h=int(h), area=int(area),
                        cx=float(cen[i][0] + x0), cy=float(cen[i][1] + y0),
                        rel=float(cen[i][1] / fh), tone=float(np.median(lum[lab == i]))))
    labf = np.zeros(fm.shape, np.int32)
    labf[y0:y1 + 1, x0:x1 + 1] = lab
    return out, labf, (x0, y0, x1, y1)


def envelope(start, seconds, rate=16000, frame_ms=30):
    p = subprocess.run([FFMPEG, '-v', 'error', '-ss', '%.3f' % start, '-t', '%.3f' % seconds,
                        '-i', V6, '-vn', '-ac', '1', '-ar', str(rate), '-f', 's16le', '-'],
                       stdout=subprocess.PIPE)
    a = np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768.0
    if a.size == 0:
        raise SystemExit('no audio in that window')
    hop = int(rate * frame_ms / 1000)
    nf = int(np.ceil(seconds * 1000 / frame_ms))
    env = np.zeros(nf, np.float32)
    for i in range(nf):
        seg = a[i * hop:(i + 1) * hop]
        if seg.size:
            env[i] = float(np.sqrt((seg ** 2).mean()))
    return env, frame_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', default='15')
    ap.add_argument('--shot-start', type=float, default=36.4)
    ap.add_argument('--seconds', type=float, default=3.0)
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--out', default='/downloads/presenter15.mp4')
    ap.add_argument('--zoom', type=float, default=0.05)
    ap.add_argument('--light', type=float, default=0.03)
    ap.add_argument('--paper', type=float, default=1.6)
    ap.add_argument('--w', type=int, default=1280)
    ap.add_argument('--h', type=int, default=720)
    a = ap.parse_args()

    ref, cln = GF.load_plate(a.plate)
    fm = white_face(ref)
    if fm is None:
        raise SystemExit('no bright face on plate %s' % a.plate)
    blobs, lab, box = marks(ref, fm)
    if len(blobs) < 2:
        raise SystemExit('not enough marks: %s' % blobs)
    fw = box[2] - box[0]; fh = box[3] - box[1]
    # his eyes are a matched pair: same size, same height, a face-width apart. The mouth is the
    # widest mark below them and between them. Paper and microphone do not pair up like that.
    best = None
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            p1, p2 = blobs[i], blobs[j]
            if abs(p1['cy'] - p2['cy']) > 0.06 * fh:
                continue
            if min(p1['area'], p2['area']) < 0.45 * max(p1['area'], p2['area']):
                continue
            sep = abs(p1['cx'] - p2['cx'])
            if not (0.18 * fw <= sep <= 0.62 * fw):
                continue
            if max(p1['h'] / p1['w'], p2['h'] / p2['w']) > 3.0:
                continue          # a strand of hair, not an eye
            # his eyes sit below his hair: of the pairs that qualify, the lowest one is the eyes
            score = (p1['cy'] + p2['cy']) / 2.0
            if best is None or score > best[0]:
                best = (score, p1, p2)
    if best is None:
        raise SystemExit('no eye pair on plate %s' % a.plate)
    _, e1, e2 = best
    eyes = [e1, e2]
    eye_cy = (e1['cy'] + e2['cy']) / 2.0
    eye_cx = (e1['cx'] + e2['cx']) / 2.0
    below = [b for b in blobs if b['cy'] > eye_cy + 0.08 * fh
             and abs(b['cx'] - eye_cx) < 0.35 * fw]
    if not below:
        raise SystemExit('no mouth below the eyes')
    mouth = max(below, key=lambda b: b['area'])
    print('face box', box)
    for b in blobs:
        print('  mark %4d,%4d %3dx%3d area %5d rel %.2f tone %.0f' % (b['x'], b['y'], b['w'],
                                                                     b['h'], b['area'], b['rel'],
                                                                     b['tone']))
    print('mouth', mouth['x'], mouth['y'], mouth['w'], mouth['h'])
    print('eyes', [(e['x'], e['y'], e['w'], e['h']) for e in eyes])

    tone = tuple(int(v) for v in np.median(ref[fm], 0))
    mouth_col = tuple(int(v) for v in np.median(ref[lab == mouth['i']], 0))
    base_no_mouth = GB.soft_fill(ref.copy(), lab, mouth, tone)
    # a blink from his own eyes: each squashed to a fifth of its height, tapered
    shut = {}
    for e in eyes:
        st = GB.squashed((lab == e['i']).astype(np.float32), int(round(e['w'] * 1.1)),
                         max(2, int(round(e['h'] * 0.2))), bow=1.2)
        shut[e['i']] = (st, int(round(e['cx'] - st.shape[1] / 2)), int(round(e['cy'] - st.shape[0] / 2)),
                        tuple(int(v) for v in np.median(ref[lab == e['i']], 0)))
    print('blink marks', [(k, v[0].shape) for k, v in shut.items()])

    env, frame_ms = envelope(a.shot_start, a.seconds)
    env = env / (np.percentile(env, 92) + 1e-6)
    env = np.clip(env, 0, 1)
    gate = np.where(env < 0.18, 0.0, env)
    print('audio frames %d, loud frames %d' % (len(gate), int((gate > 0).sum())))

    H, W = ref.shape[:2]
    small = cv2.resize(ref.astype(np.float32).mean(2), (32, 18), interpolation=cv2.INTER_AREA)
    iy, ix = np.unravel_index(int(np.argmax(small)), small.shape)
    lp = (float(ix + 0.5) * W / 32.0, float(iy + 0.5) * H / 18.0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    fall = np.exp(-(((xx - lp[0]) ** 2 + (yy - lp[1]) ** 2) / (2.0 * (0.75 * W) ** 2)))[..., None]

    # the paper: a soft disc below his face, pulled a pixel or two as he reads
    px_c = (box[0] + box[2]) / 2.0
    py_c = box[3] + 0.35 * (box[3] - box[1])
    pw = np.exp(-(((xx - px_c) ** 2 + (yy - py_c) ** 2) / (2.0 * (0.8 * (box[2] - box[0])) ** 2))).astype(np.float32)

    n = int(round(a.seconds * a.fps))
    proc = subprocess.Popen([FFMPEG, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
                             '%dx%d' % (a.w, a.h), '-r', str(a.fps), '-i', '-',
                             '-c:v', 'libx264', '-preset', 'slow', '-crf', '21',
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for i in range(n):
        t = i / a.fps
        fi = min(len(gate) - 1, int(t * 1000 / frame_ms))
        lvl = float(gate[fi])
        img = ref.copy() if lvl <= 0.01 else base_no_mouth.copy()
        if lvl > 0.01:
            # his jaw drops from his top lip: the opening keeps his mouth's top edge and grows
            # downward, and it stays inside his face
            # his mouth sits low on his face, so the opening grows about its own centre and stops
            # a little above his jaw; any more and it hangs past his chin into his collar
            jaw = mouth['y'] + int(round(mouth['h'] * 1.35))
            mh = int(round(mouth['h'] * (1.0 + 0.25 * lvl)))
            mw = int(round(mouth['w'] * (1.0 + 0.05 * lvl)))
            my = int(round(mouth['cy'] - mh / 2))
            if my + mh > jaw:
                mh = jaw - my
            mx = int(round(mouth['cx'] - mw / 2))
            img = GB.put(img, mouth_shape(mw, mh), (mx, my, mx + mw, my + mh), mouth_col, feather=0)

        if 1.55 <= t < 1.68:
            for k, (st, bx, by, col) in shut.items():
                img = GB.soft_fill(img, lab, [e for e in eyes if e['i'] == k][0], tone)
                img = GB.put(img, st, (bx, by, bx + st.shape[1], by + st.shape[0]), col, feather=0)
        dx = a.paper * np.sin(2 * np.pi * 0.45 * t)
        dy = a.paper * 0.5 * np.sin(2 * np.pi * 0.31 * t + 0.9)
        img = cv2.remap(img.astype(np.float32), (xx - dx * pw).astype(np.float32),
                        (yy - dy * pw).astype(np.float32), interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        g = 1.0 + a.light * (0.7 * np.sin(2 * np.pi * 0.42 * t) + 0.3 * np.sin(2 * np.pi * 1.3 * t + 0.5))
        img = img * (1.0 + (g - 1.0) * fall)

        z = 1.0 + a.zoom * (t / max(1e-6, a.seconds))
        cw, ch = W / z, H / z
        x0 = (W - cw) / 2.0; y0 = (H - ch) / 2.0
        frame = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize(
            (a.w, a.h), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch)), np.uint8)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()[-400:]
    proc.wait()
    if proc.returncode != 0:
        print(err)
        raise SystemExit('ffmpeg failed')
    print('wrote', a.out, os.path.getsize(a.out), 'bytes')


if __name__ == '__main__':
    main()
