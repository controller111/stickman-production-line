#!/usr/bin/env python3
"""Walk proof: the girl (slim body, her head from heads/square/girl, pyjamas) crosses a plain room.

15 s, fixed camera, full body, a short standing beat at each end, no captions and no music.
The head comes from heads/square/girl through characters/slim/head_girl (qanaa_girl_head_install),
so her chin sits on the body's neck using the neck point in front.json / side.json.

python tools/qanaa_walk_video.py -> out/qanaa/girl_walk.mp4 + three frames
"""
import os, sys, json, shutil, subprocess
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qanaa_20s as Q
import qanaa_girl_head_install as G
from stickman import pose, motion

Q.BG = os.path.join(Q.ROOT, '..', '..', 'films', 'qanaa', 'plates', 'background_no_girl', '04.webp')
OUT = os.path.join(Q.ROOT, 'out', 'qanaa')
FPS = 24
Q.SS = 1                    # render straight at 1280x720
Q.OW, Q.OH = 1280, 720
T_STAND0, T_WALK0, T_WALK1, T_END = 0.0, 2.2, 6.9, 12.8
X0 = 435.0
GROUND = Q.GROUND


def main():
    os.makedirs(OUT, exist_ok=True)
    crop, f = G.apply(Q.headlib)
    print('girl head installed from heads/square/girl; CROP', {k: (round(v[0], 1), round(v[1], 1)) for k, v in crop.items()})
    bg0 = Q.cover(Q.BG)
    mot = motion.load('walk_slow')
    v = Q.fit_speed(mot)
    print('walk speed %.0f px/s' % v)
    n = int(round(T_END * FPS))
    ff = shutil.which('ffmpeg') or '/opt/instinct/media/bin/ffmpeg'
    tmp = os.path.join(OUT, '_walk.mp4')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (Q.OW, Q.OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', tmp],
                         stdin=subprocess.PIPE)
    frames = {}
    cache = {}
    for i in range(n):
        t = i / FPS
        bg = bg0.copy()
        if t < T_WALK0:
            x = X0
            O = pose.standing('side')
        elif t < T_WALK1:
            u = t - T_WALK0
            x = X0 + v * u
            O = pose.at(mot, 'side', (u / mot['period_s']) % 1.0)
        else:
            x = X0 + v * (T_WALK1 - T_WALK0)
            O = pose.standing('side')
        key = 'stand' if (t < T_WALK0 or t >= T_WALK1) else None
        if key and key in cache:
            img, a = cache[key]
        else:
            img, a = Q.render_rgba(O, tint=True)
            if key:
                cache[key] = (img, a)
        Q.stamp(bg, img, a, x, GROUND)
        fr = bg if bg.shape[1] == Q.OW else cv2.resize(bg, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)
        p.stdin.write(fr.tobytes())
        for tag, tt in (('start', 0.9), ('quarter', 3.2), ('mid', 4.7), ('end', 12.4)):
            if abs(t - tt) < 0.5 / FPS:
                frames[tag] = fr[:, :, ::-1].copy()
    p.stdin.close(); p.wait()
    out = os.path.join(OUT, 'girl_walk.mp4')
    os.replace(tmp, out)
    for tag, im in frames.items():
        cv2.imwrite(os.path.join(OUT, 'girl_walk_%s.png' % tag), im)
        print('frame', tag, os.path.join(OUT, 'girl_walk_%s.png' % tag))
    print('wrote', out, '%.2fs %d frames' % (n / FPS, n))


if __name__ == '__main__':
    main()
