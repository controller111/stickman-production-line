"""The first minute at the new length: 1.10x narration without «النسخة النهائية», 59.27 s.

What changed from v8, and why:
  * the narration is nar_full_x110_nofinal.mp3 (265.0097 s). Its head lost 2.529 s, measured by
    aligning the two tracks' speech segments (median error 6 ms), so every old 1.10x time after
    the cut becomes t - 2.529.
  * the switch click is re-measured, not carried over: «طفيته» is the burst 42.11-43.16 s in this
    render, and the click sits at the same point inside it as it did in the old one -> 42.88 s.
  * more moving shots, on the same sets and inside the same beats: her walk to the switch is now
    two shots, so the walk to the switch is on screen in two framings.

    shot  1  p02  plate 0.85     shot  8  p03  plate 5.98   (presenter)
    shot  2  p02  plate 0.45     shot  9  p15  presenter 4.74
    shot  3  p01  plate 3.79     shot 10  p16  plate 6.33   (presenter)
    shot  4  p04  plate 3.83     shot 11  p05  ENGINE press 4.05
    shot  5  p05  ENGINE walk    shot 12  p22  ENGINE walk back 6.48
    shot  6  p05  ENGINE walk    shot 13  p08  plate 8.53
    shot  7  p06  plate 6.63     shot 14  p08  plate 8.53

    python3 first_minute_v10.py --still 12.0 15.0 45.0 49.0
    python3 first_minute_v10.py --build
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import first_minute_v8 as F8
import presenter_clip as PC
import film_build as FB
from stickman import pose

FFMPEG = F8.FFMPEG
W, H, FPS = F8.W, F8.H, F8.FPS
SPEC = F8.SPEC
NAR = '/downloads/nar_full_x110_nofinal-64d2c6af.mp3'
SHIFT = 2.529           # the removed head, measured on the two tracks
CLICK = 42.88           # «طفيته» in this render: burst 42.11-43.16 s, same point inside it
SW_OFF = -0.150         # where she stands to press: engine units, so the switch is an arm away
SW_PLATE = (425.0, 324.0)   # his switch's rocker on plate 05, plate px: measured off the clean background
SEG = '/tmp/fm11_seg'
OUT = '/downloads'

F8.CLICK = CLICK        # the press and the light read these
F8.SPEED = 1.0
PC.V6 = NAR             # the presenter's mouth follows the words in this render

# ------------------------------------------------------------------ the minute

S = [
    (1, 1, 2, 0.85, 'plate', {}),
    (2, 2, 2, 0.45, 'plate', {}),
    (3, 3, 1, 3.79, 'plate', {}),
    (4, None, 5, 4.70, 'walkmove', dict(direction=1.0, end_dx=0.00, arm=False, dark=False)),
    (5, None, 22, 4.70, 'walkmove', dict(direction=1.0, end_dx=0.30, arm=False, dark=False)),
    (6, None, 5, 4.70, 'walkmove', dict(direction=-1.0, end_dx=-0.60, arm=False, dark=False)),
    (7, 3, 1, 1.57, 'plate', {}),
    (8, 7, 3, 5.98, 'plate', {}),
    (9, 8, 15, 4.74, 'presenter', {}),
    (10, 9, 16, 6.33, 'plate', {}),
    (11, None, 5, 2.40, 'walkmove', dict(direction=1.0, end_dx=None, arm=True, dark=False)),
    (12, 10, 5, 4.05, 'press', {}),
    (13, 11, 22, 2.60, 'walkmove', dict(direction=1.0, end_dx=0.25, arm=False, dark=True)),
    (14, None, 22, 4.00, 'walkmove', dict(direction=-1.0, end_dx=-0.653, arm=False, dark=True)),
    (15, 13, 7, 8.47, 'plate', {}),
]

SPEC_ROWS = {r['shot']: r for r in json.load(open(SPEC))}
ROWS = []
TOTAL = 0.0
for shot, src, plate, dur, kind, extra in S:
    if src is not None:
        row = copy.deepcopy(SPEC_ROWS[src])
        row['shot'] = shot
        row['plate'] = plate
        row['blinks'] = [(w, a / 1.1 - SHIFT, b / 1.1 - SHIFT) for (w, a, b) in row['blinks']]
        row['mouths'] = [(w, a / 1.1 - SHIFT, b / 1.1 - SHIFT, t) for (w, a, b, t) in row['mouths']]
    else:
        row = dict(shot=shot, plate=plate, cam='in', cam_centre=[0.5, 0.5], swing=0.02,
                   blinks=[], mouths=[], who=['girl'], light=None)
    row['dur'] = dur
    row['t_in'] = TOTAL
    row['t_out'] = TOTAL + dur
    row['move'] = kind
    row.update(extra)
    ROWS.append(row)
    TOTAL += dur
print('the minute: %d shots, %.3f s' % (len(ROWS), TOTAL))


# ------------------------------------------------------------------ her walk, continued across a cut

def journey(plate):
    """the walk the plate gives her: from the right of the room to the switch, in engine units"""
    e = F8.ENG.get(plate)
    if e is None:
        e = F8.Engine(plate)
        F8.ENG[plate] = e
    ex0, _ = e.to_engine(1050.0, 900.0)
    ex1, _ = e.to_engine(568.0, 900.0)
    return e, ex1 - ex0


def walk_pose2(t, t_start, travel, u0=0.0, direction=1.0, arm=None, arm_in=0.0, end_dx=0.0):
    """v8's walk, but it can start part-way through: the second shot picks up the phase and the
    ground she has already covered, so the cut does not restart the cycle or jump her back."""
    WM = F8.walk_motion()
    u = u0 + max(0.0, t - t_start)
    travelled = min(travel, WM['v'] * u)
    dx = end_dx + direction * (travelled - travel)
    O = F8.shift(pose.at(WM['mot'], 'side', (u / WM['period']) % 1.0), dx)
    left = travel - travelled
    if left < 1e-6:
        k = min(1.0, max(0.0, (u - travel / WM['v']) / 0.55))
        k = k * k * (3 - 2 * k)
        O = F8.blend(O, F8.shift(F8.stand(t), dx), k)
    if arm is not None:
        a = min(1.0, max(0.0, (u - arm_in) / 0.35))
        a = a * a * (3 - 2 * a)
        O = F8.raise_arm(O, arm[0], arm[1], a)
    return O, travelled, left


def front_stand():
    """a front view with the feet together: two phases half a cycle apart cancel the stride"""
    WM = F8.walk_motion()
    return F8.blend(pose.at(WM['mot'], 'front', 0.0), pose.at(WM['mot'], 'front', 0.5), 0.5)


# ------------------------------------------------------------------ frames

def paint_switch(bg):
    """the switch plate the beat needs: his drawing has her hand on it but no plate on the wall"""
    K = W / 2048.0
    cx, cy = SW_PLATE[0] * K, SW_PLATE[1] * K
    w, h = 30, 40
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    x1, y1 = x0 + w, y0 + h
    cv2.rectangle(bg, (x0 + 2, y0 + 2), (x1 + 2, y1 + 2), (58, 60, 64), -1)   # shadow on the wall
    cv2.rectangle(bg, (x0, y0), (x1, y1), (182, 200, 208), -1)               # the plate
    cv2.rectangle(bg, (x0, y0), (x1, y1), (120, 132, 140), 1)
    cv2.rectangle(bg, (x0 + 7, y0 + 9), (x1 - 7, y1 - 9), (150, 166, 176), -1)  # the rocker
    cv2.rectangle(bg, (x0 + 7, y0 + 9), (x1 - 7, y1 - 9), (98, 108, 116), 1)
    cv2.circle(bg, (x0 + 5, y0 + 6), 1, (110, 120, 126), -1)
    cv2.circle(bg, (x1 - 5, y1 - 6), 1, (110, 120, 126), -1)
    return bg


def camera9(img, t, row, u, fall):
    """the plate camera, but a shot can start with the zoom the one before it ended on"""
    off = row.get('z_off', 0.0)
    pan = row.get('pan', 0.0)
    if not off and not pan:
        return F8.camera_and_light(img, t, row, u, fall)
    g = 1.0 + row['swing'] * (0.75 * np.sin(2 * np.pi * 0.55 * t + row['shot']) +
                              0.35 * np.sin(2 * np.pi * 1.7 * t + 0.7))
    img = img.astype(np.float32) * (1.0 + (g - 1.0) * fall)
    z = 1.0 + 0.06 * u + off
    cw, ch = W / z, H / z
    ccx, ccy = row['cam_centre']
    ccx = ccx + pan * u
    x0 = min(max(0.0, ccx * W - cw / 2), W - cw)
    y0 = min(max(0.0, ccy * H - ch / 2), H - ch)
    return np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize(
        (W, H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch)), np.uint8)


def engine_frame9(t, row):
    plate = '%02d' % row['plate']
    e, travel = journey(plate)
    local = t - row['t_in']
    u = local / max(1e-6, row['dur'])
    mv = row['move']
    ua, fa = F8.SWITCH_ARM[e.plate]
    if mv == 'walk':
        WM = F8.walk_motion()
        O, _, _ = walk_pose2(t, row['t_in'], WM['v'] * row['dur'], u0=row['u0'],
                             arm=(ua, fa), arm_in=row['arm_in'], end_dx=SW_OFF)
        img = e.frame(t, O=O, glow=0.02)
    elif mv == 'walkmove':
        WM = F8.walk_motion()
        travel = WM['v'] * row['dur']
        end_dx = SW_OFF if row.get('end_dx') is None else row['end_dx']
        arm = (ua, fa) if row.get('arm') else None
        O, _, _ = walk_pose2(t, row['t_in'], travel, direction=row['direction'],
                             arm=arm, arm_in=0.15, end_dx=end_dx)
        img = e.frame(t, O=O, glow=0.10 if row.get('dark') else 0.03,
                      glow_x=0.16, flip=(row['direction'] > 0))
        if row.get('dark'):
            img = F8.grade_dark(img, 0.0, e.plate)
    elif mv == 'press':
        press = 9.0 * np.exp(-((local - (CLICK - row['t_in'] - 0.22)) / 0.13) ** 2)
        O = F8.shift(F8.stand(t, arm=(ua, fa + press, 1.0), sway=0.25), SW_OFF)
        img = e.frame(t, O=O, glow=0.02)
        img = F8.grade_dark(img, F8.light_k(local, row), e.plate)
    elif mv == 'turnfront':
        # she comes round from the wall to face the room: front view, the arm lowering off the
        # switch, one step on the spot. The cut into the return then reads as the same turn.
        WM = F8.walk_motion()
        ua, fa = F8.SWITCH_ARM[e.plate]
        k = float(np.clip(local / 0.55, 0.0, 1.0)); k = k * k * (3 - 2 * k)
        walk_front = pose.at(WM['mot'], 'front', (u * 1.7) % 1.0)
        O = F8.blend(front_stand(), walk_front, 0.62)
        O = F8.raise_arm(O, ua, fa, 1.0 - k)
        O = F8.shift(O, row['dx'])
        img = e.frame(t, O=O, glow=0.14, glow_x=0.16, flip=True)
        img = F8.grade_dark(img, 0.0, e.plate)
    elif mv == 'walkback':
        O, _, _ = walk_pose2(t, row['t_in'], travel, direction=1.0, end_dx=F8.walk_motion()['v'] * row['dur'])
        img = e.frame(t, O=O, glow=0.14, glow_x=0.16, flip=True)
        img = F8.grade_dark(img, 0.0, e.plate)
    elif mv == 'turn':
        # she stops and comes round to face the room: a crossfade from the walking side view to a
        # front stand, in a room that is nearly dark, where a turn is a change of silhouette
        k = float(np.clip((local - 0.10) / 0.85, 0.0, 1.0))
        k = k * k * (3 - 2 * k)
        WM = F8.walk_motion()
        u_end = row['u0']
        travelled = min(travel, WM['v'] * u_end)
        dx = -1.0 * (travelled - travel)
        ph = (u_end / WM['period']) % 1.0
        A = e.frame(t, O=F8.shift(pose.at(WM['mot'], 'side', ph), dx),
                    glow=0.14, glow_x=0.16, flip=False)
        B = e.frame(t, O=F8.shift(front_stand(), dx), glow=0.14, glow_x=0.16, flip=False)
        img = (A.astype(np.float32) * (1 - k) + B.astype(np.float32) * k).astype(np.uint8)
        img = F8.grade_dark(img, 0.0, e.plate)
    else:
        raise SystemExit('no move on shot %d' % row['shot'])
    return camera9(img, local, row, u, F8.FALL[row['plate']])


def build_engine9(row, path):
    n = int(round(row['dur'] * FPS))
    proc = subprocess.Popen([FFMPEG, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
                             '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19',
                             '-pix_fmt', 'yuv420p', path],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(engine_frame9(row['t_in'] + i / FPS, row).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()[-400:]
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit('shot %d: %s' % (row['shot'], err))
    return path


# ------------------------------------------------------------------ build

def prepare():
    for r in ROWS:
        if r['plate'] not in F8.FALL:
            F8.FALL[r['plate']] = F8.fall_field('%02d' % r['plate'])
    F8.solve_switch()
    e22, _t22 = journey('22')
    for r in ROWS:
        if r['move'] == 'turnfront':
            r['dx'] = -0.25
    FRONT = (int(os.environ.get('FM10_FRONT_ROW', '1')), int(os.environ.get('FM10_FRONT_COL', '1')))
    art, off, k = F8.GM.mount(*FRONT)
    F8.GM.install('front', art, off, F8.headlib)
    fdx = float(os.environ.get('FM10_FDX', '-40')); fdy = float(os.environ.get('FM10_FDY', '40'))
    c = F8.headlib.CROP['front']
    F8.headlib.CROP['front'] = (c[0] + fdx, c[1] + fdy, c[2], c[3])
    print('  front head mounted from cell %s, nudged %+.0f,%+.0f' % (FRONT, fdx, fdy))
    e, _t = journey('05')
    sh = np.array([SW_OFF, 0.609])
    tgt = np.array(e.to_engine(*SW_PLATE))
    F8.SWITCH_ARM['05'] = F8.arm_to(sh, tgt, F8.FORE + F8.HAND)
    print('  switch on plate 05: she stands %.3f H off the wall, arm %s, hand lands %s' % (
        abs(SW_OFF), ['%.1f' % v for v in F8.SWITCH_ARM['05']],
        ['%.0f' % v for v in F8.hand_plate(e, F8.shift(F8.stand(0.0), SW_OFF),
                                          *F8.SWITCH_ARM['05'])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--still', nargs='*', type=float)
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--only', type=int, default=0)
    ap.add_argument('--finish', action='store_true')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    prepare()
    if a.still:
        for t in a.still:
            row = [r for r in ROWS if r['t_in'] <= t < r['t_out']][0]
            if row['move'] in ('walk', 'press', 'walkback', 'turn', 'turnfront', 'walkmove'):
                fr = engine_frame9(t, row)
                p = os.path.join(OUT, 'fm9_still_%05.2f.png' % t)
                Image.fromarray(fr).save(p)
                print('still', p, 'shot', row['shot'], row['move'])
            else:
                print('shot %d is his plate, no engine frame at %.2f' % (row['shot'], t))
        return
    if not (a.build or a.finish):
        print(__doc__)
        return
    os.makedirs(SEG, exist_ok=True)
    FB.SEG = SEG
    cache = {}
    segs = []
    t0 = time.time()
    if a.finish:
        for row in ROWS:
            segs.append(os.path.join(SEG, 'shot_%02d.mp4' % row['shot']))
        concat_and_mux(segs)
        return
    for row in ROWS:
        if a.only and row['shot'] != a.only:
            continue
        p = os.path.join(SEG, 'shot_%02d.mp4' % row['shot'])
        if a.resume and os.path.exists(p) and os.path.getsize(p) > 10000:
            segs.append(p)
            print('shot %2d kept' % row['shot'], flush=True)
            continue
        tmp = p + '.tmp.mp4'
        if row['move'] in ('walk', 'press', 'walkback', 'turn', 'turnfront', 'walkmove'):
            build_engine9(row, tmp)
            os.replace(tmp, p)
        elif row['move'] == 'presenter':
            F8.build_presenter(row, tmp)
            os.replace(tmp, p)
        else:
            p = FB.build_shot(row, FPS, cache)
        segs.append(p)
        print('shot %2d p%02d %-9s %5.2f s  at %6.2f  elapsed %.0f s' % (
            row['shot'], row['plate'], row['move'], row['dur'], row['t_in'],
            time.time() - t0), flush=True)
    concat_and_mux(segs)


def concat_and_mux(segs):
    lst = os.path.join(SEG, 'list.txt')
    with open(lst, 'w') as f:
        for s in segs:
            f.write("file '%s'\n" % s)
    cat = os.path.join(SEG, 'concat.mp4')
    subprocess.run([FFMPEG, '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', cat],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # the audio is cut to the picture, never the picture to the audio
    pr = subprocess.run(['/opt/instinct/media/bin/ffprobe', '-v', 'error', '-select_streams', 'v:0',
                         '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0', cat],
                        stdout=subprocess.PIPE).stdout.decode().strip()
    pic_s = float(pr) / FPS
    print('  picture %s frames = %.3f s; audio cut at %.3f s' % (pr, pic_s, pic_s))
    out = os.path.join(OUT, 'qanaa_first_minute_v11.mp4')
    subprocess.run([FFMPEG, '-y', '-i', cat, '-i', NAR, '-map', '0:v', '-map', '1:a',
                    '-t', '%.4f' % pic_s, '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k', out],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print('wrote', out, os.path.getsize(out), 'bytes')


if __name__ == '__main__':
    main()
