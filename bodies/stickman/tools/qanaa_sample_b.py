#!/usr/bin/env python3
"""Sample B: the girl walking away down the clean hallway, at the scale she has in his plate.

His plate 19 has her small, walking away from camera up the long corridor while the boy opens the
door. The clean background 19 has the girl taken out (the boy stays), so the rigged girl is drawn
back on it with the back-view walk track, starting where he drew her and shrinking as she goes up
the corridor. Nothing else in the frame moves.
"""
import os, sys, json, subprocess
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import qanaa_20s as Q
import qanaa_girl_head_install as G
from stickman import pose, motion
from PIL import Image, ImageDraw

OUT = os.path.join(ROOT, 'out', 'qanaa')
BG = os.path.join(Q.ROOT, '..', '..', 'films', 'qanaa', 'plates', 'background_no_girl', '19.webp')
FPS = 24
DUR = 9.05
X0, Y0 = 540.0, 730.0      # her feet where he drew her in plate 19 (x306..414, y269..487 @1280)
X1, Y1 = 578.0, 540.0      # and where they get to, further up the corridor
SX0, SX1 = 0.371, 0.300    # 218 px tall at the start, matching his drawing
PERIOD = 1.35


def main():
    G.apply(Q.headlib)
    bg0 = Q.cover(BG)
    mot = motion.load('walk_slow')
    ff = '/opt/instinct/media/bin/ffmpeg'
    n = int(round(DUR * FPS))
    tmp = os.path.join(OUT, 'sample_B_hallway_silent.mp4')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (Q.OW, Q.OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', tmp],
                         stdin=subprocess.PIPE)
    cache = {}
    for i in range(n):
        u = i / float(max(1, n - 1))
        x = X0 + (X1 - X0) * u
        y = Y0 + (Y1 - Y0) * u
        sx = SX0 + (SX1 - SX0) * u
        ph = ((i / FPS) / PERIOD) % 1.0
        key = int(round(ph * 24)) % 24
        if key not in cache:
            O = pose.at(mot, 'back', ph)
            cache[key] = Q.render_rgba(O)
        img, a = cache[key]
        bg = bg0.copy()
        Q.stamp(bg, img, a, x, y, sx)
        fr = bg if bg.shape[1] == Q.OW else cv2.resize(bg, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)
        p.stdin.write(fr.astype(np.uint8).tobytes())
    p.stdin.close(); p.wait()
    print('wrote', tmp, n, 'frames')


if __name__ == '__main__':
    main()
