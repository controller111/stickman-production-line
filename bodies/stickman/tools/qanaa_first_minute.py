#!/usr/bin/env python3
"""First minute of «قناة مش موجودة» on one compositor: every shot goes through the same
path as the 20s proof clip (soft key, contact shadow, night tint + TV rim).

The shot list follows the narration (films/qanaa/captions.ass): the girl's lines play on the
plates that actually draw her, and the anchor's lines play on the TV-screen plates as inserts
(03 / 15 / 16 are the broadcast, no character is composited there).

She is placed and sized from the plate itself: the face box measured on the reference plate is
the anchor, so her head lands where the drawn girl's head is, at the same size.

python tools/qanaa_first_minute.py --part 0 15     -> out/qanaa/_fm_00.mp4
python tools/qanaa_first_minute.py --mux           -> out/qanaa/first_minute_720p.mp4
python tools/qanaa_first_minute.py --still 3.0     -> out/qanaa/fm_still_3.0.png
"""
import os, sys, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qanaa_20s as Q
from stickman import pose, motion

FPS = 24
PLATES = os.path.abspath(os.path.join(Q.ROOT, '..', '..', 'films', 'qanaa', 'plates', 'background_no_girl'))
OUT = os.path.join(Q.ROOT, 'out', 'qanaa')
CAPS = os.path.join(Q.ROOT, 'films', 'qanaa', 'captions.ass')
VOICE = os.path.join(Q.ROOT, 'motions', 'audio', 'voice_first_minute.wav')
K = Q.W * Q.SS / 2048.0          # plate px -> render buffer px
HEAD_SCALE = float(os.environ.get('QANAA_HEAD_SCALE', '1.45'))

# face box of the drawn girl, measured on the reference plates (plate px, 2048x1152)
FACE = {'04': (696, 378, 865, 588), '22': (662, 207, 828, 414), '17': (373, 132, 1042, 840)}

# (start, end, plate, kind)   kind: seated / stand / walk / tv (insert, no character)
SHOTS = [
    dict(t=(0.00, 4.00), plate='04', kind='seated'),      # title
    dict(t=(4.00, 11.70), plate='22', kind='stand'),      # the old TV, and I love it
    dict(t=(11.70, 18.40), plate='03', kind='tv'),        # it opens by itself
    dict(t=(18.40, 25.20), plate='04', kind='seated'),    # first time / second / third
    dict(t=(25.20, 31.60), plate='16', kind='tv'),        # the anchor
    dict(t=(31.60, 36.40), plate='15', kind='tv'),        # reading from paper
    dict(t=(36.40, 43.20), plate='04', kind='seated'),    # "the girl will turn off the light"
    dict(t=(43.20, 46.50), plate='22', kind='walk'),      # she gets up and does it
    dict(t=(46.50, 53.60), plate='04', kind='seated'),    # coming back to sit
    dict(t=(53.60, 60.00), plate='22', kind='stand'),     # I thought I wanted to
]

_bg = {}
_sit = None


def plate(name):
    if name not in _bg:
        _bg[name] = Q.cover(os.path.join(PLATES, name + '.webp'))
    return _bg[name]


def shot_at(t):
    for s in SHOTS:
        if s['t'][0] <= t < s['t'][1]:
            return s
    return SHOTS[-1]


def sit_pose(t):
    """seated cross-legged, held, with breathing and a slow weight shift"""
    global _sit
    if _sit is None:
        _sit = motion.load('sit_floor')
    ph = 0.40 + 0.10 * np.sin(2 * np.pi * t / 7.0)      # stays inside seated_cross_legged
    return pose.at(_sit, 'side', ph), 2.0 * np.sin(2 * np.pi * t / 4.2)


def head_box(img, a):
    """the face in a rendered sprite: the skin blob nearest the top"""
    skin = ((img[..., 0] > 170) & (img[..., 1] > 80) & (img[..., 1] < 205) &
            (img[..., 2] < 130) & (a > 200)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(skin, connectivity=8)
    best = None
    for c in range(1, n):
        x, y, w, h, area = st[c]
        if area < 4000:                     # hands and feet are small; the face is the big one
            continue
        if best is None or area > st[best][4]:
            best = c
    if best is None:
        return None
    x, y, w, h, area = st[best]
    return x, y, w, h


def stamp_at_head(bg, img, a, plate_name, flip=False, dy=0.0):
    """scale the sprite so her face matches the face box drawn on the plate, then paste it there"""
    fx0, fy0, fx1, fy1 = FACE[plate_name]
    hb = head_box(img, a)
    if hb is None:
        return
    hx, hy, hw, hh = hb
    # the plates' girl carries a bigger head than the engine's default proportions: scaled part of
    # the way towards the drawn face box (1:1 would push her feet out of frame; engine scale reads
    # too small in the room)
    s = HEAD_SCALE
    nw, nh = max(1, int(round(img.shape[1] * s))), max(1, int(round(img.shape[0] * s)))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    hx, hy, hw, hh = hx * s, hy * s, hw * s, hh * s          # the box follows the resize
    if flip:
        img = img[:, ::-1].copy(); a = a[:, ::-1].copy()
        hx = nw - (hx + hw)
    # her face centre lands on the plate's face centre, her face top on the plate's face top
    px = int(round((fx0 + fx1) / 2 * K - (hx + hw / 2.0)))
    py = int(round(fy1 * K - (hy + hh) + dy * K))        # her chin on the drawn girl's chin
    H_, W_ = img.shape[:2]
    ys, xs = np.nonzero(a)
    if len(ys):                                          # contact shadow under her
        cx_ = px + (xs.min() + xs.max()) // 2
        cy_ = py + ys.max()
        rx_ = int(0.5 * (xs.max() - xs.min())); ry_ = max(6, int(0.05 * (ys.max() - ys.min())))
        bx0, bx1 = max(0, cx_ - rx_ - 40), min(bg.shape[1], cx_ + rx_ + 40)
        by0, by1 = max(0, cy_ - ry_ - 40), min(bg.shape[0], cy_ + ry_ + 40)
        if bx1 > bx0 and by1 > by0:
            sh = np.zeros((by1 - by0, bx1 - bx0), np.float32)
            cv2.ellipse(sh, (cx_ - bx0, cy_ - by0), (rx_, ry_), 0, 0, 360, 1.0, -1)
            sh = cv2.GaussianBlur(sh, (0, 0), 8 * Q.SS)
            roi = bg[by0:by1, bx0:bx1].astype(np.float32)
            bg[by0:by1, bx0:bx1] = np.clip(roi * (1 - 0.40 * sh[..., None]), 0, 255).astype(np.uint8)
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(bg.shape[1], px + W_), min(bg.shape[0], py + H_)
    if x1 <= x0 or y1 <= y0:
        return
    sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
    al = (a[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
    roi = bg[y0:y1, x0:x1]
    bg[y0:y1, x0:x1] = (sub * al + roi * (1 - al)).astype(np.uint8)


def frame(t):
    s = shot_at(t); u = (t - s['t'][0]) / (s['t'][1] - s['t'][0])
    bg = plate(s['plate']).copy()
    kind = s['kind']
    if kind == 'seated':
        O, bob = sit_pose(t)
        img, a = Q.render_rgba(O, 'closed', tint=True)
        stamp_at_head(bg, img, a, s['plate'], flip=True, dy=bob / Q.H * 2048)
    elif kind == 'stand':
        img, a = Q.render_rgba(pose.standing('side'), 'closed', tint=True)
        stamp_at_head(bg, img, a, s['plate'], flip=True)
    elif kind == 'walk':
        mot = motion.load('walk_slow')                 # side view at a brisk cadence
        O = pose.at(mot, 'side', ((t - s['t'][0]) / (mot['period_s'] * 0.6)) % 1.0)
        img, a = Q.render_rgba(O, 'closed', tint=True)
        stamp_at_head(bg, img, a, s['plate'], flip=True)
    else:                                              # TV insert: the broadcast itself
        img = None
    if img is not None:
        g = 0.93 + 0.09 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 2.7 + 1.3) * np.sin(2 * np.pi * t / 0.83))
        img = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
    # slow camera move so no shot sits still
    z = 1.0 + 0.05 * u
    BW, BH = Q.W * Q.SS, Q.H * Q.SS
    cw, ch = int(BW / z), int(BH / z)
    cx = int((BW - cw) / 2 + 40 * Q.SS * (u - 0.5)); cy = int((BH - ch) / 2)
    cx = max(0, min(BW - cw, cx)); cy = max(0, min(BH - ch, cy))
    return cv2.resize(bg[cy:cy + ch, cx:cx + cw], (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)


def render(a, b, path):
    n = int(round((b - a) * FPS))
    p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (Q.OW, Q.OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    for i in range(n):
        fr = frame(a + i / FPS)
        p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()
    print('wrote', path)


def mux():
    parts = sorted(f for f in os.listdir(OUT) if f.startswith('_fm_') and f.endswith('.mp4'))
    lst = os.path.join(OUT, '_fm.txt')
    with open(lst, 'w') as fh:
        for f in parts:
            fh.write("file '%s'\n" % os.path.join(OUT, f))
    cat = os.path.join(OUT, '_fm_all.mp4')
    subprocess.check_call(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', cat])
    out = os.path.join(OUT, 'first_minute_720p.mp4')
    subprocess.check_call(['ffmpeg', '-y', '-v', 'error', '-i', cat, '-i', VOICE,
                           '-vf', 'ass=%s' % CAPS, '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p',
                           '-c:a', 'aac', '-shortest', out])
    print('wrote', out)


if __name__ == '__main__':
    if '--mux' in sys.argv:
        mux()
    elif '--still' in sys.argv:
        for v in sys.argv[sys.argv.index('--still') + 1:]:
            t = float(v)
            cv2.imwrite(os.path.join(OUT, 'fm_still_%04.1f.png' % t), frame(t)[:, :, ::-1])
            print('still', t)
    else:
        a = float(sys.argv[sys.argv.index('--part') + 1]); b = float(sys.argv[sys.argv.index('--part') + 2])
        render(a, b, os.path.join(OUT, '_fm_%02d.mp4' % int(a)))
