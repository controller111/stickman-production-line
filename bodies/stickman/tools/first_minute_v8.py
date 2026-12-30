"""The first minute of «قناة مش موجودة»: shots 1-12, 0 - 67.583 s.

His plates carry the minute, with one exception he decided himself: the three shots where she is
standing are the engine's body carrying the sheet's head. Everything seated stays his drawing.

    shot  1  p02  plate      shot  7  p03  plate (presenter)
    shot  2  p02  plate      shot  8  p15  plate + presenter mouth
    shot  3  p01  plate      shot  9  p16  plate + presenter mouth
    shot  4  p04  plate      shot 10  p05  ENGINE
    shot  5  p05  ENGINE     shot 11  p22  ENGINE
    shot  6  p06  plate      shot 12  p08  plate

The engine shots take the clean plate, put her at the size and place his drawing gives her (the
difference between the reference plate and its clean background is her, so her box is measured,
not assumed), and animate only what a body does while standing: breath, a hand going to the
switch, a weight shift. The night grade, the light swing and the camera move are the same ones
the plate shots get, so the minute cuts together.

    python3 first_minute_v8.py --still 14.0 52.0
    python3 first_minute_v8.py --build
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
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import qanaa_20s as Q
import girl_mount as GM
import girl_feature as GF
import girl_blink as GB
import presenter_clip as PC
import film_build as FB
from girl_clip import mouth_shape
from stickman import pose, motion, solve, draw, head as headlib

FFMPEG = '/opt/instinct/media/bin/ffmpeg'
V6 = os.path.join(ROOT, 'out', 'qanaa', 'qanaa_film_v6_voice.mp4')
SPEC = '/downloads/qanaa_shot_spec.json'
SEG = '/tmp/fm8_seg'
OUTDIR = '/downloads'
W, H = 1280, 720
FPS = 24
FIRST = 12
T_END = 67.583
ENGINE = {5: '05', 10: '05', 11: '22'}

# ---------------------------------------------------------------- engine sprite

Q.SS = 1
Q.OW, Q.OH = W, H
Q.HPX = 800.0
Q.PYJ = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json')))
Q.PYJ['puffy'] = True
ROOT_Y = pose.THIGH + pose.SHIN + pose.ANKLE_H - 0.0015
UPPER, FORE = pose.UPPER, pose.FORE
CROP0 = copy.deepcopy(headlib.CROP)
CELL = (5, 1)                       # the side cell the mounted head was approved on
HEAD = float(os.environ.get('FM8_HEAD', '0.8'))
CHIN = float(os.environ.get('FM8_CHIN', '0.004'))       # spec chin_above_neck, H
NECKW = float(os.environ.get('FM8_NECKW', '0.004'))     # spec skin.neck_width, H
HPX_HEAD = 1166.0                   # head art px per H, the constant head.compose reports
_COMPOSE0 = headlib.compose


def install_head():
    """Mount the sheet's head and put it on the shoulders the way his drawing has it: no neck.

    The engine leaves a gap of `chin_above_neck` between the collar and the chin and fills it with
    a skin tube, so the head reads as a mask on a pole. His girl has no visible neck at all - the
    jaw meets the pyjama collar - so the head comes down by NECK_DROP and the tube is thinned to
    nothing. Nothing is redrawn: the head is the sheet's, only its placement changes."""
    headlib.CROP.clear()
    headlib.CROP.update(copy.deepcopy(CROP0))
    art, off, k = GM.mount(*CELL)
    GM.install('side', art, off, headlib)
    # hp is art px per H: a larger hp draws the same art smaller
    hp_eff = HPX_HEAD / HEAD

    def compose(view, mouth='closed'):
        out, (px, py), hp = _COMPOSE0(view, mouth)
        return out, (px, py), hp_eff

    headlib.compose = compose
    # the neck is the spec's, not a hand-placed offset: chin_above_neck puts the jaw on the collar
    # and neck_width is the skin tube between them
    solve.SPEC['chin_above_neck'] = CHIN
    draw.W_NECK = NECKW
    return art


def sprite(O, mouth='closed', tint=True):
    img, al = Q.render_rgba(O, mouth, tint=tint)
    return img, al


# ---------------------------------------------------------------- plate geometry

BOX = {}
FACE = {}


def body_box(plate):
    """the drawn girl's height and floor line: what differs from her own clean background, in the
    column of her face. The face alone is not her: in profile his drawn face is a narrow oval."""
    if plate in BOX:
        return BOX[plate]
    ref, cln = GF.load_plate(plate)
    d = np.abs(ref - cln).sum(2)
    m = (d > 60).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    fx0, fy0, fx1, fy1 = face_box(ref.astype(np.uint8), np.full(ref.shape[:2], 255, np.uint8))
    FACE[plate] = (fx0, fy0, fx1, fy1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = []
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if ar < 200:
            continue
        if x + w < fx0 - 140 or x > fx1 + 200:
            continue
        keep.append((x, y, x + w, y + h))
    if not keep:
        raise SystemExit('plate %s: no drawn girl' % plate)
    BOX[plate] = (min(k[0] for k in keep), min(k[1] for k in keep),
                  max(k[2] for k in keep), max(k[3] for k in keep))
    return BOX[plate]


def face_cx(plate):
    if plate not in FACE:
        body_box(plate)
    b = FACE[plate]
    return (b[0] + b[2]) / 2.0


def face_box(img, al):
    """the skin blob of the mounted head: the face, and the only thing that sizes her x"""
    r, g, b = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    skin = ((r > 170) & (g > 80) & (g < 205) & (b < 130) & (r - b > 80) & (al > 200)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h, area = st[i]
    if area < 2000:
        return None
    return int(x), int(y), int(x + w), int(y + h)


# ---------------------------------------------------------------- the standing body

def stand(t, arm=None, sway=0.0):
    """joint angles for a standing side view; breath in the torso with the legs held still"""
    c = {j: 0.0 for j in motion.load('walk_slow')['side']['joints']}
    br = 0.85 * np.sin(2 * np.pi * t / 4.2)          # breath, degrees of torso lean
    lean = sway * np.sin(2 * np.pi * t / 9.3)
    c['torso'] = br + lean
    c['head'] = -0.45 * br - lean                     # the head stays level while the chest moves
    for s in 'nf':
        c['thigh_' + s] = -c['torso']                 # legs do not swing with the breath
        c['shin_' + s] = 0.0
        c['foot_' + s] = 0.0
    ua, fa = (-2.0, 8.0)
    if arm is not None:
        ua = ua + (arm[0] - ua) * arm[2]
        fa = fa + (arm[1] - fa) * arm[2]
    c['upper_arm_n'], c['forearm_n'] = ua, fa
    c['upper_arm_f'], c['forearm_f'] = -2.0 + 0.3 * br, 8.0
    return pose._fk(c, np.array([0.0, ROOT_Y]))


def arm_to(shoulder_eng, target_eng, fore_len=FORE):
    """two-link IK in engine units: the near arm's angles so the hand lands on the target.

    `fore_len` is forearm plus the hand that hangs past the wrist, because the hand is what his
    drawing puts on the switch, not the wrist joint."""
    d = np.asarray(target_eng, float) - np.asarray(shoulder_eng, float)
    D = float(np.linalg.norm(d))
    D = max(abs(UPPER - fore_len) + 1e-4, min(D, UPPER + fore_len - 1e-4))
    A = np.degrees(np.arctan2(d[0], -d[1]))
    bend = np.degrees(np.arccos(np.clip((UPPER ** 2 + D ** 2 - fore_len ** 2) / (2 * UPPER * D), -1, 1)))
    ua = A - bend                                      # elbow hangs down, the forearm folds up
    ex = UPPER * np.sin(np.radians(ua))
    ey = -UPPER * np.cos(np.radians(ua))
    fa = np.degrees(np.arctan2(d[0] - ex, -(d[1] - ey)))
    return ua, ((fa - ua + 180.0) % 360.0) - 180.0


class Engine:
    """her, standing, on one plate: fixed scale and place, so nothing jitters frame to frame"""

    def __init__(self, plate):
        install_head()
        O = stand(0.0)
        img, al = sprite(O, tint=False)
        img = img[:, ::-1].copy()
        al = al[:, ::-1].copy()
        ys, xs = np.nonzero(al > 200)
        self.sy0, self.sy1, self.sx0, self.sx1 = ys.min(), ys.max(), xs.min(), xs.max()
        fb = face_box(img, al)
        if fb is None:
            raise SystemExit('no face in the sprite')
        self.fcx = (fb[0] + fb[2]) / 2.0
        bx0, by0, bx1, by1 = body_box(plate)
        self.K = W / 2048.0
        self.s = (by1 - by0) * self.K / float(self.sy1 - self.sy0)
        self.px = int(round(face_cx(plate) * self.K - self.fcx * self.s))
        self.py = int(round(by1 * self.K - self.sy1 * self.s))
        self.nw = int(round(img.shape[1] * self.s))
        self.nh = int(round(img.shape[0] * self.s))
        self.plate = plate
        ref, cln = GF.load_plate(plate)
        self.bg = np.asarray(Image.fromarray(cln.astype(np.uint8)).resize((W, H), Image.LANCZOS)).copy()
        print('  engine on plate %s: scale %.4f  paste %d,%d  sprite %dx%d  drawn body %s' % (
            plate, self.s, self.px, self.py, self.nw, self.nh, (bx0, by0, bx1, by1)))

    def to_engine(self, X, Y):
        """plate px (2048 space) -> engine units, through the fixed place"""
        Xs = (X * self.K - self.px)                     # flipped, scaled sprite px
        Ys = (Y * self.K - self.py)
        Xs = ((self.nw - 1) - Xs) / self.s              # unmirror, back to buffer px
        Ys = Ys / self.s
        w = Q.HPX * Q.SS * 1.9
        h = Q.HPX * Q.SS * 1.45
        return (Xs - w / 2.0) / (Q.HPX * Q.SS), (h * 0.88 - Ys) / (Q.HPX * Q.SS)

    def frame(self, t, arm=None, sway=0.0, glow=0.0, glow_x=0.30, O=None, flip=True):
        if O is None:
            O = stand(t, arm=arm, sway=sway)
        img, al = sprite(O, tint=True)
        nw, nh = self.nw, self.nh
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        al = cv2.resize(al, (nw, nh), interpolation=cv2.INTER_AREA)
        if flip:
            img = img[:, ::-1].copy()
            al = al[:, ::-1].copy()
            px = self.px
        else:
            px = int(round(self.px + (nw - 1) - 2.0 * self.fcx * self.s))
        bg = self.bg.copy()
        py = self.py
        Hh, Ww = img.shape[:2]
        x0, y0 = max(0, px), max(0, py)
        x1, y1 = min(W, px + Ww), min(H, py + Hh)
        sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
        a_ = (al[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
        roi = bg[y0:y1, x0:x1]
        if glow:                                        # the television light landing on her
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            gx = glow_x * W
            fall = np.exp(-((xx - gx) ** 2) / (2.0 * (0.30 * W) ** 2))[..., None]
            sub = np.clip(sub.astype(np.float32) * (1.0 + glow * fall), 0, 255).astype(np.uint8)
        bg[y0:y1, x0:x1] = (sub * a_ + roi * (1 - a_)).astype(np.uint8)
        # her own contact shadow, so she is not pasted on
        ys, xs = np.nonzero(al)
        cx_ = px + (xs.min() + xs.max()) // 2
        cy_ = py + ys.max()
        rx_ = int(0.30 * (xs.max() - xs.min()))
        ry_ = max(5, int(0.035 * (ys.max() - ys.min())))
        bx0, bx1 = max(0, cx_ - rx_ - 40), min(W, cx_ + rx_ + 40)
        by0, by1 = max(0, cy_ - ry_ - 40), min(H, cy_ + ry_ + 40)
        sh = np.zeros((by1 - by0, bx1 - bx0), np.float32)
        cv2.ellipse(sh, (cx_ - bx0, cy_ - by0), (rx_, ry_), 0, 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 7)
        roi = bg[by0:by1, bx0:bx1].astype(np.float32)
        bg[by0:by1, bx0:bx1] = np.clip(roi * (1 - 0.38 * sh[..., None]), 0, 255).astype(np.uint8)
        return bg



# ---------------------------------------------------------------- the walk

WALK = None


def walk_motion():
    """the engine's own walk, the one the old man film used, and its measured ground speed"""
    global WALK
    if WALK is None:
        mot = motion.load('walk_slow')
        WALK = dict(mot=mot, period=float(mot['period_s']), v=float(mot['speed_H_per_s']))
        print('  walk: one cycle %.3f s, ground speed %.4f H/s' % (WALK['period'], WALK['v']))
    return WALK


def shift(O, dx):
    return {k: (v + np.array([dx, 0.0]) if isinstance(v, np.ndarray) else v) for k, v in O.items()}


def blend(A, B, k):
    """k=0 gives A, k=1 gives B, joint by joint, so a walk can settle into a stand"""
    out = {}
    for key in A:
        a, b = A[key], B[key]
        if isinstance(a, np.ndarray):
            out[key] = a + (b - a) * k
        elif isinstance(a, (int, float)):
            out[key] = a + (b - a) * k
        else:
            out[key] = b
    return out


def raise_arm(O, ua, fa, k=1.0):
    """put the near arm at (ua, fa) instead of wherever the walk has it, blended in by k"""
    if k <= 0:
        return O
    sh = O['shoulder_a']
    el1 = sh + np.array([np.sin(np.radians(ua)) * UPPER, -np.cos(np.radians(ua)) * UPPER])
    wr1 = el1 + np.array([np.sin(np.radians(ua + fa)) * FORE, -np.cos(np.radians(ua + fa)) * FORE])
    out = dict(O)
    out['elbow_a'] = O['elbow_a'] + (el1 - O['elbow_a']) * k
    out['wrist_a'] = O['wrist_a'] + (wr1 - O['wrist_a']) * k
    return out


# the television screen on each plate, the one light the switch does not control
TV = {'05': (58, 262, 178, 398), '22': (52, 246, 178, 418)}


def grade_dark(img, k, plate=None):
    """k = 1 is the room as he drew it, k = 0 is the room after the switch.

    The room light goes; the television does not, so its screen and the glow around it keep
    their brightness and everything else falls away from them."""
    if k >= 0.999:
        return img
    src = img.astype(np.float32)
    base = DARK + (1.0 - DARK) * k
    f = src * base
    if plate in TV:
        x0, y0, x1, y1 = TV[plate]
        m = np.zeros(img.shape[:2], np.float32)
        m[max(0, y0 - 26):y1 + 26, max(0, x0 - 26):x1 + 26] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), 16)[..., None]
        f = f + src * (1.0 - base) * (m * 0.92)
    f[..., 2] *= 1.0 + 0.12 * (1.0 - k)
    return np.clip(f, 0, 255).astype(np.uint8)


def walk_pose(t, t_start, travel, settle=0.55, arm=None, arm_in=0.0, direction=1.0):
    """her, walking from where she was to where she has to be, then standing.

    The body advances at the walk's own ground speed and the phase runs with it, so the planted
    foot stays planted: the cycle moves the foot back under the body at exactly that speed."""
    W = walk_motion()
    u = max(0.0, t - t_start)
    travelled = min(travel, W['v'] * u)
    dx = direction * (travelled - travel)   # she starts `travel` short of where she has to end
    O = shift(pose.at(W['mot'], 'side', (u / W['period']) % 1.0), dx)
    left = travel - travelled
    if left < 1e-6:                                  # she has arrived: settle into the stand
        k = min(1.0, max(0.0, (u - travel / W['v']) / settle))
        k = k * k * (3 - 2 * k)
        O = blend(O, shift(stand(t), dx), k)
    if arm is not None:                              # his note: the arm is up while she walks
        a = min(1.0, max(0.0, (u - arm_in) / 0.35))
        a = a * a * (3 - 2 * a)
        O = raise_arm(O, arm[0], arm[1], a)
    return O, travelled, left


# ---------------------------------------------------------------- per-shot build

def camera_and_light(img, t, row, u, fall):
    g = 1.0 + row['swing'] * (0.75 * np.sin(2 * np.pi * 0.55 * t + row['shot']) +
                              0.35 * np.sin(2 * np.pi * 1.7 * t + 0.7))
    img = img.astype(np.float32) * (1.0 + (g - 1.0) * fall)
    cam = row['cam']
    ccx, ccy = row['cam_centre']
    if cam == 'detail':
        z = 1.10 + 0.16 * u
        ccx_, ccy_ = ccx, ccy
    elif cam == 'right':
        z = 1.05
        ccx_, ccy_ = ccx + 0.04 * (u - 0.5), ccy
    else:
        z = 1.0 + 0.06 * u
        ccx_, ccy_ = ccx, ccy
    cw, ch = W / z, H / z
    x0 = min(max(0.0, ccx_ * W - cw / 2), W - cw)
    y0 = min(max(0.0, ccy_ * H - ch / 2), H - ch)
    return np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize(
        (W, H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch)), np.uint8)


def fall_field(plate):
    ref, _ = GF.load_plate(plate)
    small = cv2.resize(ref.astype(np.float32).mean(2), (32, 18), interpolation=cv2.INTER_AREA)
    iy, ix = np.unravel_index(int(np.argmax(small)), small.shape)
    lp = (float(ix + 0.5) * W / 32.0, float(iy + 0.5) * H / 18.0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.exp(-(((xx - lp[0]) ** 2 + (yy - lp[1]) ** 2) / (2.0 * (0.75 * W) ** 2)))[..., None]


ENG = {}
CLICK = float(os.environ.get('FM8_CLICK', '49.95'))    # the word in the narration, its own time
SPEED = float(os.environ.get('FM8_SPEED', '1.0'))
DARK = 0.42


def light_k(local, row):
    """1 while the room is lit, falling to 0 on the click, with the bulb's one last blink"""
    c = CLICK / SPEED - row['t_in']
    if local < c:
        return 1.0
    k = max(0.0, 1.0 - (local - c) / 0.12)
    k *= 1.0 - 0.35 * np.exp(-((local - c - 0.05) / 0.035) ** 2)
    return k


def engine_frame(t, row):
    plate = '%02d' % row['plate']
    if plate not in ENG:
        ENG[plate] = Engine(plate)
    e = ENG[plate]
    dur = row['dur']
    local = t - row['t_in']
    arm = None
    sway = 0.0
    glow = 0.0
    ua, fa = SWITCH_ARM[e.plate]
    if row['shot'] == 5:
        # the walk, with her arm already up the way he asked for it
        ex1, _ = e.to_engine(568.0, 900.0)
        ex0, _ = e.to_engine(1050.0, 900.0)
        O, travelled, left = walk_pose(t, row['t_in'], ex1 - ex0, arm=(ua, fa), arm_in=0.15)
        sway = 0.0
        glow = 0.02
        img = e.frame(t, O=O, glow=glow)
        u = local / max(1e-6, dur)
        return camera_and_light(img, local, row, u, FALL[row['plate']])
    if row['shot'] == 10:
        # her hand presses the switch and the light goes out on the click in the narration
        press = 9.0 * np.exp(-((local - (CLICK / SPEED - row['t_in'] - 0.22)) / 0.13) ** 2)
        arm = (ua, fa + press, 1.0)
        img = e.frame(t, arm=arm, sway=0.25, glow=0.02)
        img = grade_dark(img, light_k(local, row), e.plate)
        u = local / max(1e-6, dur)
        return camera_and_light(img, local, row, u, FALL[row['plate']])
    # shot 11: the walk back, in the dark the switch left the room in
    ex1, _ = e.to_engine(568.0, 900.0)
    ex0, _ = e.to_engine(1050.0, 900.0)
    O, travelled, left = walk_pose(t, row['t_in'], abs(ex0 - ex1), direction=-1.0)
    img = e.frame(t, O=O, glow=0.14, glow_x=0.16, flip=False)
    img = grade_dark(img, 0.0, e.plate)
    u = local / max(1e-6, dur)
    return camera_and_light(img, local, row, u, FALL[row['plate']])


def walk_clip(plate, out, seconds=8.375, start_x=1050.0, fps=FPS):
    """the walk on its own: she comes from the right of the room to the switch, and stops."""
    e = ENG.get(plate) or Engine(plate)
    ENG[plate] = e
    ex0, _ = e.to_engine(start_x, 900.0)
    ex1, _ = e.to_engine(568.0, 900.0)
    travel = ex1 - ex0
    WM = walk_motion()
    print('  travel %.3f H, %.2f s of walking at %.4f H/s' % (travel, travel / WM['v'], WM['v']))
    row = dict(shot=5, plate=int(plate), t_in=0.0, dur=seconds, cam='right', cam_centre=[0.5, 0.5], swing=0.02)
    fall = fall_field(plate)
    n = int(round(seconds * fps))
    proc = subprocess.Popen([FFMPEG, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                             '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast',
                             '-crf', '19', '-pix_fmt', 'yuv420p', out],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for i in range(n):
        t = i / fps
        O, travelled, left = walk_pose(t, 0.0, travel)
        img = e.frame(t, glow=0.02, O=O)
        proc.stdin.write(camera_and_light(img, t, row, t / seconds, fall).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()[-300:]
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(err)
    print('wrote', out, os.path.getsize(out))


def build_engine(row, path):
    n = int(round(row['dur'] * FPS))
    proc = subprocess.Popen([FFMPEG, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast',
                             '-crf', '19', '-pix_fmt', 'yuv420p', path],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(engine_frame(row['t_in'] + i / FPS, row).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()[-300:]
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit('shot %d: %s' % (row['shot'], err))
    return path


def build_presenter(row, path):
    """his plate, his eyes blinking, his mouth moving on his own words"""
    ref, cln = GF.load_plate('%02d' % row['plate'])
    wf = PC.white_face(ref)
    blobs, lab, box = PC.marks(ref, wf)
    blobs.sort(key=lambda b: b['cy'])
    fw, fh = box[2] - box[0], box[3] - box[1]
    best = None
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            p1, p2 = blobs[i], blobs[j]
            if abs(p1['cy'] - p2['cy']) > 0.06 * fh:
                continue
            if min(p1['area'], p2['area']) < 0.45 * max(p1['area'], p2['area']):
                continue
            if not (0.18 * fw <= abs(p1['cx'] - p2['cx']) <= 0.62 * fw):
                continue
            if max(p1['h'] / p1['w'], p2['h'] / p2['w']) > 3.0:
                continue
            sc = (p1['cy'] + p2['cy']) / 2.0
            if best is None or sc > best[0]:
                best = (sc, p1, p2)
    e1, e2 = best[1], best[2]
    eye_cy = (e1['cy'] + e2['cy']) / 2.0
    eye_cx = (e1['cx'] + e2['cx']) / 2.0
    below = [b for b in blobs if b['cy'] > eye_cy + 0.08 * fh and abs(b['cx'] - eye_cx) < 0.35 * fw]
    mouth = max(below, key=lambda b: b['area'])
    tone = tuple(int(v) for v in np.median(ref[wf], 0))
    mcol = tuple(int(v) for v in np.median(ref[lab == mouth['i']], 0))
    shut = []
    for e in (e1, e2):
        st = GB.squashed((lab == e['i']).astype(np.float32), int(round(e['w'] * 1.1)),
                         max(2, int(round(e['h'] * 0.2))), bow=1.2)
        shut.append((st, int(round(e['cx'] - st.shape[1] / 2)),
                     int(round(e['cy'] - st.shape[0] / 2)),
                     tuple(int(v) for v in np.median(ref[lab == e['i']], 0))))
    env, ms = PC.envelope(row['t_in'], row['dur'])
    env = np.clip(env / (np.percentile(env, 92) + 1e-6), 0, 1)
    gate = np.where(env < 0.18, 0.0, env)
    base = GB.soft_fill(ref.copy(), lab, mouth, tone)
    h, w = ref.shape[:2]
    small = cv2.resize(ref.astype(np.float32).mean(2), (32, 18), interpolation=cv2.INTER_AREA)
    iy, ix = np.unravel_index(int(np.argmax(small)), small.shape)
    lp = (float(ix + 0.5) * w / 32.0, float(iy + 0.5) * h / 18.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fall = np.exp(-(((xx - lp[0]) ** 2 + (yy - lp[1]) ** 2) / (2.0 * (0.75 * w) ** 2)))[..., None]
    gw = np.exp(-(((xx - eye_cx) ** 2 + (yy - eye_cy) ** 2) / (2.0 * 520.0 ** 2))).astype(np.float32)
    n = int(round(row['dur'] * FPS))
    proc = subprocess.Popen([FFMPEG, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast',
                             '-crf', '19', '-pix_fmt', 'yuv420p', path],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        lvl = float(gate[min(len(gate) - 1, int(t * 1000 / ms))])
        img = ref.copy() if lvl <= 0.01 else base.copy()
        if lvl > 0.01:
            mh = int(round(mouth['h'] * (1.0 + 0.25 * lvl)))
            mw = int(round(mouth['w'] * (1.0 + 0.05 * lvl)))
            my = int(round(mouth['cy'] - mh / 2))
            mx = int(round(mouth['cx'] - mw / 2))
            jaw = mouth['y'] + int(round(mouth['h'] * 1.35))
            if my + mh > jaw:
                mh = jaw - my
            img = GB.put(img, mouth_shape(mw, mh), (mx, my, mx + mw, my + mh), mcol, feather=0)
        for who, a, b in row['blinks']:
            if a <= row['t_in'] + t < b:
                for st, bx, by, col in shut:
                    img = GB.soft_fill(img, lab, None, tone) if False else img
                    img = GB.put(img, st, (bx, by, bx + st.shape[1], by + st.shape[0]), col, feather=0)
        dx = 4.0 * np.sin(2 * np.pi * 0.33 * t)
        dy = 2.4 * np.sin(2 * np.pi * 0.47 * t + 1.1)
        img = cv2.remap(img.astype(np.float32), (xx - dx * gw).astype(np.float32),
                        (yy - dy * gw).astype(np.float32), interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        g = 1.0 + row['swing'] * (0.75 * np.sin(2 * np.pi * 0.55 * t + row['shot']) +
                                  0.35 * np.sin(2 * np.pi * 1.7 * t + 0.7))
        img = img * (1.0 + (g - 1.0) * fall)
        z = 1.0 + 0.06 * (t / max(1e-6, row['dur']))
        cw, ch = w / z, h / z
        x0 = (w - cw) / 2.0
        y0 = (h - ch) / 2.0
        fr = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize(
            (W, H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch)), np.uint8)
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()[-300:]
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit('shot %d: %s' % (row['shot'], err))
    return path


# ---------------------------------------------------------------- switch arm

SWITCH_ARM = {}


def solve_switch():
    """the near arm's angles for a wrist where his drawing puts her wrist: at the light switch"""
    for plate in ('05', '22'):
        if plate not in ENG:
            ENG[plate] = Engine(plate)
        e = ENG[plate]
        O = stand(0.0)
        tgt = e.to_engine(*SWITCH_WRIST)
        SWITCH_ARM[plate] = (75.0, 140.0) if plate == '05' else arm_to(O['shoulder_a'], tgt, FORE + HAND)
        hand = hand_plate(e, O, *SWITCH_ARM[plate])
        print('  plate %s: hand reaches %s, the switch is at %s' % (
            plate, ['%.0f' % v for v in hand], SWITCH_WRIST))
        print('  plate %s shoulder %s wrist target %s -> arm %s' % (
            plate, ['%.3f' % v for v in O['shoulder_a']], ['%.3f' % v for v in tgt],
            ['%.1f' % v for v in SWITCH_ARM[plate]]))


def hand_plate(e, O, ua, fa):
    """where the drawn hand lands, in plate px, for a pair of arm angles"""
    sh = O['shoulder_a']
    el = sh + np.array([np.sin(np.radians(ua)) * UPPER, -np.cos(np.radians(ua)) * UPPER])
    wr = el + np.array([np.sin(np.radians(ua + fa)) * FORE, -np.cos(np.radians(ua + fa)) * FORE])
    hd = wr + np.array([np.sin(np.radians(ua + fa)) * HAND, -np.cos(np.radians(ua + fa)) * HAND])
    w = Q.HPX * Q.SS * 1.9
    h = Q.HPX * Q.SS * 1.45
    Xs = w / 2.0 + hd[0] * Q.HPX
    Ys = h * 0.88 - hd[1] * Q.HPX
    Xs = (e.nw - 1) - Xs * e.s
    Ys = Ys * e.s
    return (e.px + Xs) / e.K, (e.py + Ys) / e.K


# the light switch his drawing has her touching, in plate px (2048 space), measured on plate 05
SWITCH_WRIST = (485.0, 385.0)
HAND = 0.135            # how far the drawn hand reaches past the wrist joint, engine units


FALL = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--still', nargs='*', type=float)
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--only', type=int, default=0)
    ap.add_argument('--finish', action='store_true')
    ap.add_argument('--walk', action='store_true')
    a = ap.parse_args()
    rows = [r for r in json.load(open(SPEC)) if r['shot'] <= FIRST]
    for r in rows:
        FALL[r['plate']] = fall_field('%02d' % r['plate'])
    if a.walk:
        walk_clip('05', '/downloads/girl_walk_p05.mp4')
        return
    if a.still or a.build:
        solve_switch()
    if a.still:
        os.makedirs(SEG, exist_ok=True)
        for t in a.still:
            row = [r for r in rows if r['t_in'] <= t < r['t_out']][0]
            if row['shot'] in ENGINE:
                fr = engine_frame(t, row)
            else:
                fr = None
            if fr is not None:
                p = os.path.join(OUTDIR, 'fm8_still_%05.2f.png' % t)
                Image.fromarray(fr).save(p)
                print('still', p, 'shot', row['shot'], 'plate', row['plate'])
        return
    if not (a.build or a.walk):
        print(__doc__)
        return
    os.makedirs(SEG, exist_ok=True)
    FB.SEG = SEG
    cache = {}
    segs = []
    t0 = time.time()
    if a.finish:
        for row in rows:
            segs.append(os.path.join(SEG, 'shot_%02d.mp4' % row['shot']))
        concat_and_mux(segs)
        return
    for row in rows:
        if a.only and row['shot'] != a.only:
            continue
        p = os.path.join(SEG, 'shot_%02d.mp4' % row['shot'])
        if row['shot'] in ENGINE:
            tmp = p + '.tmp.mp4'
            build_engine(row, tmp)
            os.replace(tmp, p)
        elif row['shot'] == 8 and row['plate'] == 15:
            # only plate 15: his mouth is drawn shut there. On plates 7 and 16 it is drawn open and
            # reads as speaking on its own - any generated mouth there finds the studio background
            # instead of his mouth and puts a black blob beside his head.
            tmp = p + '.tmp.mp4'
            build_presenter(row, tmp)
            os.replace(tmp, p)
        else:
            p = FB.build_shot(row, FPS, cache)
        segs.append(p)
        print('shot %2d p%02d %-6s %5.2f s  elapsed %.0f s' % (
            row['shot'], row['plate'], row['cam'], row['dur'], time.time() - t0), flush=True)
    concat_and_mux(segs)


def concat_and_mux(segs):
    lst = os.path.join(SEG, 'list.txt')
    with open(lst, 'w') as f:
        for s in segs:
            f.write("file '%s'\n" % s)
    cat = os.path.join(SEG, 'concat.mp4')
    subprocess.run([FFMPEG, '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', cat],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    aud = os.path.join(SEG, 'first_minute.wav')
    subprocess.run([FFMPEG, '-y', '-v', 'error', '-i', V6, '-t', '%.3f' % T_END, '-vn',
                    '-acodec', 'pcm_s16le', aud], check=True)
    out = os.path.join(OUTDIR, 'qanaa_first_minute.mp4')
    subprocess.run([FFMPEG, '-y', '-i', cat, '-i', aud, '-map', '0:v', '-map', '1:a',
                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k', '-shortest', out],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print('wrote', out, os.path.getsize(out), 'bytes')


if __name__ == '__main__':
    main()
