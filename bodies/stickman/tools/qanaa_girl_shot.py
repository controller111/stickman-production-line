#!/usr/bin/env python3
"""Her, as the engine's own character: the stick-man body and base head, his wig on the head,
her colours and her pyjama set up inside the engine, driven by the movement file, composited
on one of his clean backgrounds at the reference position and size.

Nothing is cut out of his drawings and no engine file is edited.

    python tools/qanaa_girl_shot.py shot      # the walk-forward-and-back shot + stills
    python tools/qanaa_girl_shot.py calib     # is the walk calibrated to this body?
"""
import json, math, os, subprocess, sys
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from stickman import pose, draw, motion, head as headlib, solve   # read-only
from qanaa_girl_head_install import apply as install_girl_head

OUT = os.path.join(ROOT, 'out', 'qanaa')
os.makedirs(OUT, exist_ok=True)
BG = os.path.join(REPO, 'films', 'qanaa', 'plates', 'background_no_girl', '22.webp')
REFPLATE = os.path.join(REPO, 'films', 'qanaa', 'plates', 'reference', '22.webp')

# her, at the reference: plate 22, hair top y=159, sole y=1039, pelvis x=800 -> H=880 px
REF = {'hpx': 880.0, 'pelvis_x': 800.0, 'sole_y': 1039.0}

OUTFIT = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json'), encoding='utf-8'))
OUTFIT['puffy'] = True          # his pyjama is baggy: the engine's winter cut, not a tight tube

KEY = np.array([255, 0, 255], float)
STRIDE = 0.463      # H per period, measured off the planted foot (run.py's 0.4185 is the pre-rescale stride)


def setup():
    install_girl_head(headlib)
    return headlib


def character_layer(O, size, origin, hpx):
    """exact alpha, no colour fringe: the same drawing on black and on white
    (on black C_b = a*C, on white C_w = a*C + (1-a)*255 -> a = 1-(C_w-C_b)/255, C = C_b/a)"""
    blk = np.zeros((size[1], size[0], 3), np.uint8)
    wht = np.full((size[1], size[0], 3), 255, np.uint8)
    draw.character(blk, O, OUTFIT, origin, hpx)
    draw.character(wht, O, OUTFIT, origin, hpx)
    a = 1.0 - (wht.astype(float) - blk.astype(float)).mean(2) / 255.0
    a = np.clip(a, 0.0, 1.0).astype(np.float32)
    rgb = np.clip(blk.astype(float) / np.maximum(a[..., None], 1e-3), 0, 255).astype(np.uint8)
    return rgb, a


def ref_for(bg):
    """the reference numbers carried onto this background's size (his clean plate is 2096x1184)"""
    k = bg.shape[1] / 2048.0
    return {'hpx': REF['hpx'] * k, 'pelvis_x': REF['pelvis_x'] * k, 'sole_y': REF['sole_y'] * k, 'k': k}


def frame(bg, O, x_px, hpx=None, mirror=True, R=None):
    """draw her at x_px on the background; mirrored so she faces the way his plate draws her"""
    R = R or REF
    hpx = hpx or R['hpx']
    h, w = bg.shape[:2]
    rgb, a = character_layer(O, (w, h), (x_px, R['sole_y']), hpx)
    if mirror:
        rgb = rgb[:, ::-1].copy(); a = a[:, ::-1].copy()
    return np.clip(rgb * a[..., None] + bg.astype(float) * (1 - a[..., None]), 0, 255).astype(np.uint8)


def walk_track(n_frames, fps=24, period=None, stride=None):
    """forward, turn, back: same movement file, the travel reversed on the return leg"""
    mot = motion.load('walk_slow')
    period = period or motion.load('walk')['period_s']
    if stride is None:
        stride = measured_stride(mot)[0]
    print('stride %.4f H per period %.4f s (run.py constant 0.4185)' % (stride, period))
    per_sec = stride * REF['hpx'] / period                    # px/s at reference scale
    half = n_frames // 2
    for f in range(n_frames):
        t = f / fps
        if f < half:
            x = REF['pelvis_x'] - per_sec * t
            mirror = True
            p = (t / period) % 1.0
        else:
            t2 = (f - half) / fps
            x = REF['pelvis_x'] - per_sec * (half / fps) + per_sec * t2
            mirror = False
            p = (t2 / period) % 1.0
        yield f, pose.at(mot, 'side', p), x, mirror


def shot(seconds=10.0, fps=24, name='girl_engine_walk'):
    setup()
    bg = np.array(Image.open(BG).convert('RGB'))
    R = ref_for(bg)
    mot = motion.load('walk_slow')
    period = mot['period_s']              # his walk at its own cadence, not sped up
    stride = STRIDE
    per_sec = stride * R['hpx'] / period
    n = int(seconds * fps)
    half = n // 2
    path = os.path.join(OUT, name + '.mp4')
    ff = '/opt/instinct/media/bin/ffmpeg'
    pr = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', '%dx%d' % (bg.shape[1], bg.shape[0]), '-r', str(fps), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'veryfast', path],
                          stdin=subprocess.PIPE)
    stills = {}
    x_mid = R['pelvis_x'] + per_sec * (half / fps)
    for f in range(n):
        if f < half:                      # out from the reference position, facing right
            x = R['pelvis_x'] + per_sec * (f / fps)
            mirror, p = False, ((f / fps) / period) % 1.0
        else:                             # back to the reference position, facing left
            x = x_mid - per_sec * ((f - half) / fps)
            mirror, p = True, (((f - half) / fps) / period) % 1.0
        img = frame(bg, pose.at(mot, 'side', p), x, R=R, mirror=mirror)
        pr.stdin.write(img.tobytes())
        if f in (6, half // 2, half + 6, n - 8):
            stills[f] = img.copy()
    pr.stdin.close(); pr.wait()
    keys = sorted(stills)
    small = [cv2.resize(stills[k], (1024, 578), interpolation=cv2.INTER_AREA) for k in keys]
    sheet = np.vstack([np.hstack(small[i:i + 2]) for i in range(0, len(small), 2)])
    Image.fromarray(sheet).save(os.path.join(OUT, name + '_stills.png'))
    print(path)
    print(os.path.join(OUT, name + '_stills.png'))
    print('stride %.4f H/period, travel %.1f px/s' % (stride, per_sec))


def calib():
    """is the movement file calibrated to this body?"""
    mot = motion.load('walk_slow')
    print('walk_slow period %.4f s, authored speed %.4f H/s' % (mot['period_s'], mot.get('speed_H_per_s', 0)))
    print('solve.SCALE = %.4f  (motion lengths authored for a %.3f H leg, this body has %.3f)'
          % (solve.SCALE, 0.259, -solve.ANKLE[1]))
    print('bone lengths: thigh %.4f shin %.4f upper %.4f fore %.4f  neck_up %.4f'
          % (solve.THIGH, solve.SHIN, solve.UPPER, solve.FORE, solve.NECK_UP))
    rows = []
    for i in range(24):
        p = i / 24.0
        O = pose.at(mot, 'side', p)
        soles = {}
        for t in 'ab':
            ang = O['foot_' + t]
            low = pose.shoe_low(ang)
            soles[t] = O['ankle_' + t][1] + low
        planted = 'a' if soles['a'] <= soles['b'] else 'b'
        rows.append((p, soles['a'], soles['b'], planted, O['ankle_' + planted][0]))
    print('\n  phase  sole_n   sole_f   planted  planted_foot_x')
    for r in rows:
        print('%6.3f %8.4f %8.4f   %s   %8.4f' % r)
    # the planted foot's backward speed while it is on the ground = the speed the body must travel
    v = []
    for i in range(len(rows)):
        p0, s0n, s0f, pl0, x0 = rows[i]
        p1, s1n, s1f, pl1, x1 = rows[(i + 1) % len(rows)]
        if pl0 == pl1:
            dp = (p1 - p0) % 1.0
            v.append((p0, (x1 - x0) / dp / mot['period_s']))
    vs = [x[1] for x in v]
    print('\nplanted foot travels %.4f H/s (mean), %.4f..%.4f' % (np.mean(vs), min(vs), max(vs)))
    print('run.py uses stride 0.4185 H per period -> %.4f H/s at period %.4f'
          % (0.4185 / mot['period_s'], mot['period_s']))
    print('measured stride per period: %.4f H' % (-np.mean(vs) * mot['period_s']))
    st, span, foot = measured_stride(mot)
    print('planted foot %s: stride %.4f H over %.3f of the cycle -> %.4f H/s, %.4f H per period'
          % (foot, st, span, st / (span * mot['period_s']), st / span))
    print('the run.py constant 0.4185 H per period is %.1f%% short of %.4f (ratio %.3f, solve.SCALE %.3f)'
          % (100 * (st / span / 0.4185 - 1), st / span, st / span / 0.4185, solve.SCALE))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'shot'
    if cmd == 'shot':
        shot()
    elif cmd == 'calib':
        calib()
