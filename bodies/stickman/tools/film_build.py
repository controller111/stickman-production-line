"""Build all 47 shots from the spec and assemble the film.

Per shot: the plate, its own camera move, the light on that plate moving, the characters drifting
as blocks, blinks where the spec puts them, the seven mouth events, nothing else. Encoded per shot
and concatenated, then the v6 audio is muxed on and the captions stay a sidecar.

    python3 film_build.py --spec /downloads/qanaa_shot_spec.json --out /downloads/qanaa_film_v7.mp4
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import girl_feature as GF
import girl_blink as GB
import presenter_clip as PC
from girl_clip import mouth_shape

FFMPEG = '/opt/instinct/media/bin/ffmpeg'
V6 = '/workspace/stickman-production-line/bodies/stickman/out/qanaa/qanaa_film_v6_voice.mp4'
SEG = '/tmp/qanaa_seg'
W, H = 1280, 720


def features_for(plate, who):
    """Face marks for whoever is in the frame on this plate."""
    ref, cln = GF.load_plate('%02d' % plate)
    out = {}
    if 'girl' in who:
        fm = GF.face_mask(ref, cln)
        if fm is not None:
            f, _ = GF.features(ref, fm)
            if f:
                out['girl'] = dict(eye=f['eye'], mouth=f['mouth'], lab=f['lab'],
                                   tone=tuple(int(v) for v in np.median(ref[fm], 0)))
    if 'presenter' in who:
        wf = PC.white_face(ref)
        if wf is not None:
            try:
                blobs, lab, box = PC.marks(ref, wf)
                blobs.sort(key=lambda b: b['cy'])
                tone = tuple(int(v) for v in np.median(ref[wf], 0))
                out['presenter'] = dict(blobs=blobs, lab=lab, box=box, tone=tone)
            except Exception as e:
                print('   presenter marks failed:', e)
    return ref, out


def build_shot(row, fps, cache):
    plate = row['plate']
    if plate not in cache:
        cache[plate] = features_for(plate, row['who'])
    ref, feat = cache[plate]
    h, w = ref.shape[:2]
    dur = row['dur']
    n = int(round(dur * fps))

    # the light source on this plate: the brightest area of it
    small = cv2.resize(ref.astype(np.float32).mean(2), (32, 18), interpolation=cv2.INTER_AREA)
    iy, ix = np.unravel_index(int(np.argmax(small)), small.shape)
    lp = (float(ix + 0.5) * w / 32.0, float(iy + 0.5) * h / 18.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fall = np.exp(-(((xx - lp[0]) ** 2 + (yy - lp[1]) ** 2) / (2.0 * (0.75 * w) ** 2)))[..., None]

    # drift centre: whoever is in the frame
    cx = w * 0.5
    cy = h * 0.5
    for key in ('girl', 'presenter'):
        if key in feat:
            if key == 'girl':
                cx, cy = feat['girl']['eye']['cx'], feat['girl']['eye']['cy']
            else:
                cx, cy = (feat['presenter']['box'][0] + feat['presenter']['box'][2]) / 2.0, \
                         (feat['presenter']['box'][1] + feat['presenter']['box'][3]) / 2.0
            break
    gw = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 520.0 ** 2))).astype(np.float32)

    # the marks to draw
    girl = feat.get('girl')
    shut = None
    if girl and any(b[0] == 'girl' for b in row['blinks']):
        st = GB.squashed((girl['lab'] == girl['eye']['i']).astype(np.float32),
                         int(round(girl['eye']['w'] * 1.15)),
                         max(2, int(round(girl['eye']['h'] * 0.2))), bow=1.6)
        shut = (st, int(round(girl['eye']['cx'] - st.shape[1] / 2)),
                int(round(girl['eye']['cy'] - st.shape[0] / 2)),
                tuple(int(v) for v in np.median(ref[girl['lab'] == girl['eye']['i']], 0)))
    pre = feat.get('presenter')
    p_shut = []
    if pre and any(b[0] == 'presenter' for b in row['blinks']) and len(pre['blobs']) >= 2:
        fw = pre['box'][2] - pre['box'][0]
        fh = pre['box'][3] - pre['box'][1]
        best = None
        for i in range(len(pre['blobs'])):
            for j in range(i + 1, len(pre['blobs'])):
                p1, p2 = pre['blobs'][i], pre['blobs'][j]
                if abs(p1['cy'] - p2['cy']) > 0.06 * fh:
                    continue
                if min(p1['area'], p2['area']) < 0.45 * max(p1['area'], p2['area']):
                    continue
                sep = abs(p1['cx'] - p2['cx'])
                if not (0.18 * fw <= sep <= 0.62 * fw):
                    continue
                if max(p1['h'] / p1['w'], p2['h'] / p2['w']) > 3.0:
                    continue
                sc = (p1['cy'] + p2['cy']) / 2.0
                if best is None or sc > best[0]:
                    best = (sc, p1, p2)
        if best:
            for e in (best[1], best[2]):
                st = GB.squashed((pre['lab'] == e['i']).astype(np.float32),
                                 int(round(e['w'] * 1.1)), max(2, int(round(e['h'] * 0.2))), bow=1.2)
                p_shut.append((st, int(round(e['cx'] - st.shape[1] / 2)),
                               int(round(e['cy'] - st.shape[0] / 2)),
                               tuple(int(v) for v in np.median(ref[pre['lab'] == e['i']], 0))))

    base_ref = ref
    base_nomouth = GB.soft_fill(ref.copy(), girl['lab'], girl['mouth'], girl['tone']) if girl else ref
    cam = row['cam']
    ccx, ccy = row['cam_centre']
    seg = os.path.join(SEG, 'shot_%02d.mp4' % row['shot'])
    proc = subprocess.Popen([FFMPEG, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                             '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast',
                             '-crf', '19', '-pix_fmt', 'yuv420p', seg],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for i in range(n):
        t = i / fps
        u = t / max(1e-6, dur)
        img = base_nomouth.copy()
        # mouth
        for who, a, b, txt in row['mouths']:
            if a <= row['t_in'] + t < b and girl:
                m = girl['mouth']
                lvl = 1.0 if txt != 'reaction, two frames' else 0.55
                mh = int(round(m['h'] * (1.0 + 1.0 * lvl)))
                mw = int(round(m['w']))
                my = int(round(m['cy'] - mh / 2))
                if my + mh > girl['lab'].shape[0]:
                    mh = girl['lab'].shape[0] - my - 2
                mx = int(round(m['cx'] - mw / 2))
                img = GB.put(img, mouth_shape(mw, mh), (mx, my, mx + mw, my + mh),
                             tuple(int(v) for v in np.median(ref[girl['lab'] == m['i']], 0)), feather=0)
        # blinks
        for who, a, b in row['blinks']:
            if a <= row['t_in'] + t < b:
                if who == 'girl' and shut:
                    img = GB.soft_fill(img, girl['lab'], girl['eye'], girl['tone'])
                    st, bx, by, col = shut
                    img = GB.put(img, st, (bx, by, bx + st.shape[1], by + st.shape[0]), col, feather=0)
                elif who == 'presenter' and p_shut:
                    for st, bx, by, col in p_shut:
                        img = GB.put(img, st, (bx, by, bx + st.shape[1], by + st.shape[0]), col, feather=0)
        # drift
        dx = 4.0 * np.sin(2 * np.pi * 0.33 * t)
        dy = 2.4 * np.sin(2 * np.pi * 0.47 * t + 1.1)
        img = cv2.remap(img.astype(np.float32), (xx - dx * gw).astype(np.float32),
                        (yy - dy * gw).astype(np.float32), interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        # light
        g = 1.0 + row['swing'] * (0.75 * np.sin(2 * np.pi * 0.55 * t + row['shot']) +
                                  0.35 * np.sin(2 * np.pi * 1.7 * t + 0.7))
        img = img * (1.0 + (g - 1.0) * fall)
        # camera
        if cam == 'detail':
            z = 1.10 + 0.16 * u
            ccx_, ccy_ = ccx, ccy
        elif cam == 'right':
            z = 1.05
            ccx_, ccy_ = ccx + 0.04 * (u - 0.5), ccy
        else:
            z = 1.0 + 0.06 * u
            ccx_, ccy_ = ccx, ccy
        cw, ch = w / z, h / z
        x0 = min(max(0.0, ccx_ * w - cw / 2), w - cw)
        y0 = min(max(0.0, ccy_ * h - ch / 2), h - ch)
        frame = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize(
            (W, H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch)), np.uint8)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()[-300:]
    proc.wait()
    if proc.returncode != 0:
        print('shot %d ffmpeg failed: %s' % (row['shot'], err))
        return None
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', default='/downloads/qanaa_shot_spec.json')
    ap.add_argument('--out', default='/downloads/qanaa_film_v7.mp4')
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--from', dest='frm', type=int, default=1)
    ap.add_argument('--to', dest='to', type=int, default=47)
    a = ap.parse_args()
    os.makedirs(SEG, exist_ok=True)
    rows = json.load(open(a.spec))
    cache = {}
    segs = []
    t0 = time.time()
    for row in rows:
        if row['shot'] < a.frm or row['shot'] > a.to:
            continue
        segp = os.path.join(SEG, 'shot_%02d.mp4' % row['shot'])
        if os.path.exists(segp) and os.path.getsize(segp) > 2000:
            segs.append(segp)
            continue
        s = build_shot(row, a.fps, cache)
        if s:
            segs.append(s)
        print('shot %2d plate %2d %s  %.1f s  elapsed %.0f s' % (
            row['shot'], row['plate'], row['cam'], row['dur'], time.time() - t0), flush=True)
    if a.to < 47:
        print('partial run to shot %d, %d segments' % (a.to, len(segs)))
        return
    lst = os.path.join(SEG, 'list.txt')
    with open(lst, 'w') as f:
        for s in segs:
            f.write("file '%s'\n" % s)
    cat = os.path.join(SEG, 'concat.mp4')
    subprocess.run([FFMPEG, '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', cat],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([FFMPEG, '-y', '-i', cat, '-i', V6, '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
                    '-c:a', 'aac', '-b:a', '128k', '-shortest', a.out],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print('wrote', a.out, os.path.getsize(a.out), 'bytes in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
