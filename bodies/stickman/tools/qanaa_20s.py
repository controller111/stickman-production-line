#!/usr/bin/env python3
"""20-second proof clip for «قناة مش موجودة»: she turns to camera, walks four steps, talks.

The outfit is the engine's own `winter` cut, recoloured blue with white stars and saved in
`characters/slim/outfits_pyjama.json`; no engine file is edited. The body is the repo's
stickman, the head/wig are the layers already in characters/slim/head/.

python tools/qanaa_20s.py     -> out/qanaa/qanaa_20s.mp4 + three stills
"""
import os, sys, json, shutil, subprocess, numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from stickman import pose, draw, motion, talk
from stickman import head as headlib
# the head layers carry a wider canvas now (padded so nothing is cut); the pivot origin follows
headlib.CROP['front'] = (-32.4, -4.7, 385, 413)
_hc = os.path.join(ROOT, 'characters', 'slim', 'head', 'head_crop.json')
if os.path.exists(_hc):
    for _v, (_cx, _cy) in json.load(open(_hc)).items():
        headlib.CROP[_v] = (_cx, _cy, headlib.CROP[_v][2], headlib.CROP[_v][3])

W, H, SS = 1920, 1080, 2
OW, OH = 1280, 720
FPS = 24
BG = '/downloads/pkg/background_no_girl/04.webp'
OUT = os.path.join(ROOT, 'out', 'qanaa')
WAV = os.path.join(ROOT, 'motions', 'audio', 'voice_8s.wav')
OUTFIT_FILE = os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama.json')
PYJ = json.load(open(OUTFIT_FILE))

GROUND, HPX, X0 = 930, 560, 300
T_TURN0, T_TURN1 = 1.2, 2.2          # the turn happens here
T_WALK0, T_WALK1 = 5.0, 12.0
T_TALK0 = 12.0
WALK_PERIOD = 2.5                     # four steps over five seconds
STILLS = (2.6, 8.6, 15.0)


def cover(path):
    im = cv2.imread(path)
    if im is not None:
        im = im[:, :, ::-1]
    if im is None:
        from PIL import Image
        im = np.array(Image.open(path).convert('RGB'))[:, :, ::-1]
    k = max(W / im.shape[1], H / im.shape[0])
    im = cv2.resize(im, (int(round(im.shape[1] * k)), int(round(im.shape[0] * k))), interpolation=cv2.INTER_LANCZOS4)
    x0, y0 = (im.shape[1] - W) // 2, im.shape[0] - H
    return cv2.resize(im[y0:y0 + H, x0:x0 + W], (W * SS, H * SS), interpolation=cv2.INTER_LANCZOS4)


def render_rgba(O, mouth='closed', *, tint):
    """the character alone on a key colour, so it can be scaled and laid on the plate.

    `tint` is the night grade of the 20 s clip and has no default: a caller has to say whether it
    wants the character lit by a television or in plain daylight. Inheriting it by accident put a
    cool multiply over a daylight scene and turned his orange face into 188,127,7."""
    w, h = int(HPX * SS * 1.9), int(HPX * SS * 1.45)
    img = np.full((h, w, 3), (255, 0, 255), np.uint8)
    draw.character(img, O, PYJ, (w / 2, h * 0.88), HPX * SS, mouth)
    # soft key: how magenta the pixel is gives its alpha, then the magenta is unmixed out of
    # the colour, so the silhouette has no pink fringe against the plate
    f0 = img.astype(np.float32)
    d = np.clip(np.minimum(f0[..., 0], f0[..., 2]) - f0[..., 1], 0, 255)
    a = 1.0 - d / 255.0
    rgb = (f0 - (1 - a)[..., None] * np.array([255, 0, 255], np.float32)) / np.maximum(a, 0.08)[..., None]
    img = np.clip(rgb, 0, 255).astype(np.uint8)
    a = (a * 255).astype(np.uint8)
    # night light: cool multiply, then a warm rim on the side facing the TV (screen left)
    f = img.astype(np.float32) * (np.array([0.74, 0.82, 0.97], np.float32) if tint else 1.0)
    ys, xs = np.nonzero(a)
    if len(xs) and tint:
        x0, x1 = xs.min(), xs.max(); w = max(1, x1 - x0)
        warm = np.clip(1.0 - (np.arange(img.shape[1]) - x0) / (0.22 * w), 0, 1)[None, :, None]
        f = f + warm * np.array([26, 15, 5], np.float32)
    img = np.clip(f, 0, 255).astype(np.uint8)
    return img, a


def stamp(bg, img, a, x, y, sx=1.0):
    if sx != 1.0:
        nw = max(1, int(round(img.shape[1] * sx)))
        img = cv2.resize(img, (nw, img.shape[0]), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (nw, a.shape[0]), interpolation=cv2.INTER_AREA)
    px = int(round(x * SS - img.shape[1] / 2)); py = int(round(y * SS - img.shape[0] * 0.88))
    # soft contact shadow under the feet, drawn only in its own little box
    cx_, cy_ = int(round(x * SS)), int(round(y * SS + 3 * SS))
    rx_, ry_ = int(0.30 * HPX * SS), int(0.035 * HPX * SS)
    bx0, bx1 = max(0, cx_ - rx_ - 30), min(bg.shape[1], cx_ + rx_ + 30)
    by0, by1 = max(0, cy_ - ry_ - 30), min(bg.shape[0], cy_ + ry_ + 30)
    if bx1 > bx0 and by1 > by0:
        sh = np.zeros((by1 - by0, bx1 - bx0), np.float32)
        cv2.ellipse(sh, (cx_ - bx0, cy_ - by0), (rx_, ry_), 0, 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 9 * SS)
        roi2 = bg[by0:by1, bx0:bx1].astype(np.float32)
        bg[by0:by1, bx0:bx1] = np.clip(roi2 * (1 - 0.45 * sh[..., None]), 0, 255).astype(np.uint8)
    H_, W_ = img.shape[:2]
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(bg.shape[1], px + W_), min(bg.shape[0], py + H_)
    if x1 <= x0 or y1 <= y0: return
    sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
    al = (a[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
    roi = bg[y0:y1, x0:x1]
    bg[y0:y1, x0:x1] = (sub * al + roi * (1 - al)).astype(np.uint8)


def fit_speed(mot, lo=40, hi=240):
    """the engine's walk track is not IK: pick the body speed that leaves the planted
    foot standing still, instead of trusting the nominal stride rate."""
    def spread(v):
        prev, runs = None, []
        for i in range(int((T_WALK1 - T_WALK0) * FPS)):
            u = i / FPS
            O = pose.at(mot, 'side', (u / WALK_PERIOD) % 1.0)
            p = 'a' if O['ankle_a'][1] >= O['ankle_b'][1] else 'b'
            f = v * u + O['ankle_' + p][0] * HPX
            if prev and prev[0] == p: runs[-1][1].append(f)
            else: runs.append([p, [f]])
            prev = (p, f)
        return float(np.median([max(v_) - min(v_) for s_, v_ in runs if len(v_) >= 4]))
    return float(min(((spread(v), v) for v in range(lo, hi, 2)))[1])


def mouths():
    cfg = motion.load('talk')['lipsync']
    a, r = talk.read_wav(WAV)
    return talk.mouth_track(a, r, FPS, cfg)


def main():
    os.makedirs(OUT, exist_ok=True)
    bg0 = cover(BG)
    mot = motion.load('walk_slow')
    px_per_s = fit_speed(mot)
    print('walk speed %.0f px/s (fitted so the planted foot does not slide)' % px_per_s)
    M = mouths()
    print('mouth track', len(M), 'frames; walk %.0f px/s' % px_per_s)
    n = int(round(T_TALK0 * FPS)) + len(M)
    tmp = os.path.join(OUT, '_20.mp4')
    ff = shutil.which('ffmpeg')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (OW, OH),
                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                          '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        bg = bg0.copy()
        if t < T_TURN0:                                        # standing, side on
            img, a = render_rgba(pose.standing('side'), tint=True); stamp(bg, img, a, X0, GROUND)
        elif t < T_TURN1:                                      # turning to camera
            u = (t - T_TURN0) / (T_TURN1 - T_TURN0)
            img, a = render_rgba(pose.standing('side'), tint=True); stamp(bg, img, a, X0, GROUND, max(0.12, 1 - u))
            img, a = render_rgba(pose.standing('front'), tint=True); stamp(bg, img, a, X0, GROUND, max(0.12, u))
        elif t < T_WALK0:                                      # standing, facing camera
            img, a = render_rgba(pose.standing('front'), tint=True); stamp(bg, img, a, X0, GROUND)
        elif t < T_WALK1:                                      # four steps, side on
            u = t - T_WALK0
            O = pose.at(mot, 'side', (u / WALK_PERIOD) % 1.0)
            img, a = render_rgba(O, tint=True); stamp(bg, img, a, X0 + px_per_s * u, GROUND)
        else:                                                  # talking to camera
            m = M[min(i - int(round(T_TALK0 * FPS)), len(M) - 1)]
            img, a = render_rgba(pose.standing('front'), m, tint=True)
            stamp(bg, img, a, X0 + px_per_s * (T_WALK1 - T_WALK0), GROUND)
        f = cv2.resize(bg, (OW, OH), interpolation=cv2.INTER_AREA)
        p.stdin.write(f.tobytes())
        if any(abs(t - s) < 0.5 / FPS for s in STILLS):
            cv2.imwrite(os.path.join(OUT, 'clip20_%04.1f.jpg' % t), f[:, :, ::-1])
    p.stdin.close(); p.wait()
    out = os.path.join(OUT, 'qanaa_20s.mp4')
    subprocess.check_call([ff, '-y', '-loglevel', 'error', '-i', tmp, '-i', WAV,
                           '-filter_complex', '[1:a]adelay=%d|%d[a]' % (int(T_TALK0 * 1000), int(T_TALK0 * 1000)),
                           '-map', '0:v', '-map', '[a]', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k',
                           '-shortest', out])
    os.remove(tmp)
    print('wrote', out, '%.2fs' % (n / FPS))


if __name__ == '__main__':
    main()
