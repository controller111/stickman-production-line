#!/usr/bin/env python3
"""The walk proof, two ways in one clip: the current walk beside the bent-knee walk.

Same room, same fixed camera, same path and timing, so the only difference between the panels is
the leg motion. Both wear the cut wig from his sheet.

    python tools/qanaa_walk_final.py -> out/qanaa/girl_walk_compare.mp4 + four frames
"""
import os, sys, shutil, subprocess
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import qanaa_20s as Q
import qanaa_girl_head_install as G
from qanaa_walk_bent import pose_bent
from stickman import pose, motion
from PIL import Image, ImageDraw, ImageFont

Q.BG = os.path.join(Q.ROOT, '..', '..', 'films', 'qanaa', 'plates', 'background_no_girl', '04.webp')
OUT = os.path.join(Q.ROOT, 'out', 'qanaa')
FPS = 24
T_WALK0, T_WALK1, T_END = 2.2, 6.9, 12.8
X0 = 435.0
PANEL = 640


def main():
    os.makedirs(OUT, exist_ok=True)
    crop, f = G.apply(Q.headlib)
    print('girl head installed', {k: (round(v[0], 1), round(v[1], 1)) for k, v in crop.items()})
    bg0 = Q.cover(Q.BG)
    mot = motion.load('walk_slow')
    v = Q.fit_speed(mot)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
    n = int(round(T_END * FPS))
    ff = shutil.which('ffmpeg') or '/opt/instinct/media/bin/ffmpeg'
    tmp = os.path.join(OUT, '_cmp.mp4')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (2 * PANEL, Q.OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', tmp],
                         stdin=subprocess.PIPE)
    frames = {}
    cache = {}
    for i in range(n):
        t = i / FPS
        if t < T_WALK0:
            x = X0; pa = None
        elif t < T_WALK1:
            u = t - T_WALK0; x = X0 + v * u; pa = (u / mot['period_s']) % 1.0
        else:
            x = X0 + v * (T_WALK1 - T_WALK0); pa = None
        outs = []
        for bent in (False, True):
            key = (bent, pa is None)
            if key in cache:
                img, a = cache[key]
            else:
                O = pose.standing('side') if pa is None else (
                    pose_bent(mot, pa) if bent else pose.at(mot, 'side', pa))
                img, a = Q.render_rgba(O, tint=True)
                if pa is None:
                    cache[key] = (img, a)
            bg = bg0.copy()
            Q.stamp(bg, img, a, x, Q.GROUND)
            fr = bg if bg.shape[1] == Q.OW else cv2.resize(bg, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)
            cx = int(round(x))
            x0 = min(max(0, cx - PANEL // 2), Q.OW - PANEL)
            outs.append(fr[:, x0:x0 + PANEL])
        both = np.hstack(outs)
        pil = Image.fromarray(both[..., ::-1])
        d = ImageDraw.Draw(pil)
        for k, label in ((12, 'current walk'), (PANEL + 12, 'bent knee')):
            d.rectangle([k - 6, 10, k + 132, 38], fill=(18, 18, 18))
            d.text((k, 14), label, font=font, fill=(240, 240, 240))
        arr = np.asarray(pil)[:, :, ::-1].copy()
        p.stdin.write(arr.tobytes())
        for tag, tt in (('start', 0.9), ('quarter', 3.2), ('mid', 4.7), ('end', 12.4)):
            if abs(t - tt) < 0.5 / FPS:
                frames[tag] = arr.copy()
    p.stdin.close(); p.wait()
    out = os.path.join(OUT, 'girl_walk_compare.mp4')
    os.replace(tmp, out)
    for tag, im in frames.items():
        cv2.imwrite(os.path.join(OUT, 'girl_walk_compare_%s.png' % tag), im)
        print('frame', tag)
    print('wrote', out, '%.2fs %d frames' % (n / FPS, n))


if __name__ == '__main__':
    main()
