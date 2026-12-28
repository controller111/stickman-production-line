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
def _stride():
    """the stride the movement file actually walks at, from the table qanaa_stride.py writes"""
    p = os.path.join(ROOT, 'motions', '_stride.json')
    if os.path.exists(p):
        return json.load(open(p))['stride'].get('walk_slow', 0.4463)
    return 0.4185 * 1.112


STRIDE = _stride()  # H per cycle, measured off the planted foot (run.py's 0.4185 is the pre-rescale stride)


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
    # a mirror about the canvas centre only keeps her at x_px if she is drawn at w-1-x_px first
    draw_x = (w - 1 - x_px) if mirror else x_px
    rgb, a = character_layer(O, (w, h), (draw_x, R['sole_y']), hpx)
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


def _encode(frames_iter, path, size, fps):
    ff = '/opt/instinct/media/bin/ffmpeg'
    pr = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', '%dx%d' % size, '-r', str(fps), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'veryfast', path],
                          stdin=subprocess.PIPE)
    for im in frames_iter:
        pr.stdin.write(im.tobytes())
    pr.stdin.close(); pr.wait()
    return path


def shot(seconds=10.0, fps=24, name='girl_engine_walk'):
    """two shots, hard cut: walk right, then walk left. No flip, no drawn turn."""
    setup()
    bg = np.array(Image.open(BG).convert('RGB'))
    R = ref_for(bg)
    mot = motion.load('walk_slow')
    period = mot['period_s']
    per_sec = STRIDE * R['hpx'] / period
    n = int(seconds * fps) // 2
    x0 = R['pelvis_x']
    x1 = x0 + per_sec * (n / fps)

    def leg(x_from, direction, mirror):
        for f in range(n):
            x = x_from + direction * per_sec * (f / fps)
            yield frame(bg, pose.at(mot, 'side', ((f / fps) / period) % 1.0), x, R=R, mirror=mirror)

    size = (bg.shape[1], bg.shape[0])
    pa = _encode(leg(x0, +1, False), os.path.join(OUT, name + '_1_right.mp4'), size, fps)
    pb = _encode(leg(x1, -1, True), os.path.join(OUT, name + '_2_left.mp4'), size, fps)
    ff = '/opt/instinct/media/bin/ffmpeg'
    lst = os.path.join(OUT, '_concat.txt')
    open(lst, 'w').write('file %s\nfile %s\n' % (pa, pb))
    both = os.path.join(OUT, name + '.mp4')
    subprocess.run([ff, '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', both], check=True)
    # stills: one from each shot
    bg2 = bg
    st = [frame(bg2, pose.at(mot, 'side', 0.15), x0 + per_sec * 1.5, R=R, mirror=False),
          frame(bg2, pose.at(mot, 'side', 0.15), x1 - per_sec * 1.5, R=R, mirror=True)]
    sheet = np.vstack([np.hstack([cv2.resize(i, (1024, 578), interpolation=cv2.INTER_AREA) for i in st])])
    Image.fromarray(sheet).save(os.path.join(OUT, name + '_stills.png'))
    print(both)
    print(pa); print(pb)
    print(os.path.join(OUT, name + '_stills.png'))
    print('stride %.4f H/period, travel %.1f px/s' % (STRIDE, per_sec))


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


def shot_single(seconds=10.0, fps=24, name='girl_engine_walk_single'):
    """ten seconds, one direction, no cut: she crosses the room and passes the reference position"""
    setup()
    bg = np.array(Image.open(BG).convert('RGB'))
    R = ref_for(bg)
    mot = motion.load('walk_slow')
    period = mot['period_s']
    per_sec = STRIDE * R['hpx'] / period
    n = int(seconds * fps)
    travel = per_sec * (n / fps)
    x0 = min(max(0.0, (bg.shape[1] - travel) / 2.0), bg.shape[1] - travel - R['hpx'] * 0.15)
    def frames():
        for f in range(n):
            yield frame(bg, pose.at(mot, 'side', ((f / fps) / period) % 1.0), x0 + per_sec * (f / fps), R=R, mirror=False)
    path = _encode(frames(), os.path.join(OUT, name + '.mp4'), (bg.shape[1], bg.shape[0]), fps)
    still = frame(bg, pose.at(mot, 'side', 0.15), x0 + per_sec * (n / fps) * 0.5, R=R, mirror=False)
    Image.fromarray(still).save(os.path.join(OUT, name + '_still.png'))
    print(path, 'start x %.0f end x %.0f travel %.0f px' % (x0, x0 + travel, travel))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'shot'
    if cmd == 'shot':
        shot()
    elif cmd == 'single':
        shot_single()
    elif cmd == 'calib':
        calib()
