#!/usr/bin/env python3
"""The girl's proof clip: stand -> three steps -> stand -> talk, side view, fixed camera,
on the clean living-room plate. Feet are kept planted by moving the character with the
walk's own travel rate (the same rate run.py scrolls the background with).

python tools/qanaa_clip.py            -> out/qanaa/qanaa_clip.mp4 + 4 stills
"""
import os, sys, shutil, subprocess, numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from stickman import pose, draw, motion, talk

W, H, SS = 1920, 1080, 2
FPS = 24
BG = '/downloads/pkg/background_no_girl/04.webp'
OUT = os.path.join(ROOT, 'out', 'qanaa')
WAV = os.path.join(ROOT, 'motions', 'audio', 'voice_clip.wav')
OUTFIT = 'pyjama'
GROUND = 985          # feet line in the 1080 frame
HPX = 700             # character height in px
X0 = 620              # where she starts, px
T_STAND1, T_STAND2 = 0.75, 0.75
CYCLES = 1.5          # three steps
TALK_START_TOL = 0.0


def background():
    im = cv2.imread(BG)
    if im is None:
        from PIL import Image
        im = np.array(Image.open(BG).convert('RGB'))[:, :, ::-1]
    k = max(W / im.shape[1], H / im.shape[0])
    im = cv2.resize(im, (int(round(im.shape[1] * k)), int(round(im.shape[0] * k))), interpolation=cv2.INTER_LANCZOS4)
    x0, y0 = (im.shape[1] - W) // 2, im.shape[0] - H
    return cv2.resize(im[y0:y0 + H, x0:x0 + W], (W * SS, H * SS), interpolation=cv2.INTER_LANCZOS4)


def timeline():
    mot = motion.load('walk_slow'); period = mot['period_s']
    px_per_s = 0.4185 * pose.K / period * HPX
    t_walk = CYCLES * period
    t_talk = talk_duration()
    t = [0.0, T_STAND1, T_STAND1 + t_walk, T_STAND1 + t_walk + T_STAND2, T_STAND1 + t_walk + T_STAND2 + t_talk]
    return mot, period, px_per_s, t


def talk_duration():
    import wave
    with wave.open(WAV, 'rb') as w:
        return w.getnframes() / w.getframerate()


def frame(i, bg, mot, period, px_per_s, t):
    ft = i / FPS
    if ft < t[1]:                                   # standing
        O, mouth, x = pose.standing('side'), 'closed', X0
    elif ft < t[2]:                                 # walking
        p = ((ft - t[1]) / period) % 1.0
        O, mouth, x = pose.at(mot, 'side', p), 'closed', X0 + px_per_s * (ft - t[1])
    elif ft < t[3]:                                 # standing again
        O, mouth, x = pose.standing('side'), 'closed', X0 + px_per_s * (t[2] - t[1])
    else:                                           # talking
        n = int(round((ft - t[3]) * FPS))
        mouth = MOUTHS[min(n, len(MOUTHS) - 1)]
        O, x = pose.standing('side'), X0 + px_per_s * (t[2] - t[1])
    img = bg.copy()
    draw.character(img, O, OUTFIT, (x * SS, GROUND * SS), HPX * SS, mouth)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def slide_report(mot, period, px_per_s, t):
    """planted foot must not drift: report the world-x spread inside each stance run"""
    rows, prev = [], None
    for i in range(int(t[2] * FPS) - int(t[1] * FPS)):
        ft = t[1] + i / FPS
        O = pose.at(mot, 'side', ((ft - t[1]) / period) % 1.0)
        x = X0 + px_per_s * (ft - t[1])
        foot = {s: x + O['ankle_' + s][0] * HPX for s in 'rl'}
        z = {s: O['ankle_' + s][1] for s in 'rl'}
        planted = 'r' if z['r'] <= z['l'] else 'l'
        if prev and prev[0] == planted:
            rows[-1][1].append(foot[planted])
        else:
            rows.append([planted, [foot[planted]]])
        prev = (planted, foot[planted])
    for s, xs in rows:
        print('planted %s  n=%2d  spread %.1f px' % (s, len(xs), max(xs) - min(xs)))


def main():
    global MOUTHS
    os.makedirs(OUT, exist_ok=True)
    mot, period, px_per_s, t = timeline()
    cfg = motion.load('talk')['lipsync']
    a, r = talk.read_wav(WAV)
    MOUTHS = talk.mouth_track(a, r, FPS, cfg)
    print('timeline', ['%.2f' % v for v in t], 'talk mouths', len(MOUTHS), 'px/s %.1f' % px_per_s)
    slide_report(mot, period, px_per_s, t)
    bg = background()
    n = int(round(t[4] * FPS))
    tmp = os.path.join(OUT, '_clip.mp4')
    ff = shutil.which('ffmpeg')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'medium', '-crf', '18', tmp],
                         stdin=subprocess.PIPE)
    for i in range(n):
        f = frame(i, bg, mot, period, px_per_s, t)
        p.stdin.write(f[:, :, ::-1].tobytes())
        if i in STILLS:
            cv2.imwrite(os.path.join(OUT, 'clip_%02d.jpg' % i), f[:, :, ::-1])
    p.stdin.close(); p.wait()
    delay = int(round(t[3] * 1000))
    out = os.path.join(OUT, 'qanaa_clip.mp4')
    subprocess.check_call([ff, '-y', '-loglevel', 'error', '-i', tmp, '-i', WAV, '-filter_complex',
                           '[1:a]adelay=%d|%d[a]' % (delay, delay), '-map', '0:v', '-map', '[a]',
                           '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-shortest', out])
    os.remove(tmp)
    print('wrote', out, '%.2fs' % (n / FPS))


STILLS = set()


def pick_stills():
    """four frames: standing, mid-walk, after the steps, talking"""
    mot, period, px_per_s, t = timeline()
    return [int(round(v * FPS)) for v in (t[1] * 0.55, t[1] + period * 0.6, t[2] + T_STAND2 * 0.5, t[3] + 0.6)]


if __name__ == '__main__':
    mot, period, px_per_s, t = timeline()
    STILLS.update(pick_stills())
    main()
