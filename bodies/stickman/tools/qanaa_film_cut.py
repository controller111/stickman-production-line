#!/usr/bin/env python3
"""The 26-panel cut: his plates, every panel with a slow camera move so nothing is dead frozen.

Panel 01 is cut from the approved table, so the film opens on the TV close-up. Each panel gets one
move, alternating push-in and lateral drift, eased in and out, amplitude kept under 1.08 and the
crop kept inside the plate so no edge of his art is ever revealed. Plates are only ever scaled DOWN
to 1280x720, never up.
"""
import os, sys, subprocess
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
PL = os.path.join(REPO, 'films', 'qanaa', 'plates')
OUT = os.path.join(ROOT, 'out', 'qanaa', 'qanaa_film.mp4')
FPS, OW, OH = 24, 1280, 720
PW, PH = 2048, 1152

# (plate number, seconds, move) move: 'in' push-in, 'left'/'right' lateral drift, 'settle' slow out
SHOTS = [(2, 3.0, 'in'), (3, 3.0, 'left'), (4, 4.0, 'in'), (5, 3.0, 'right'), (6, 4.0, 'in'),
         (7, 3.0, 'settle'), (8, 3.0, 'in'), (9, 4.0, 'left'), (10, 4.0, 'in'), (11, 3.0, 'right'),
         (12, 4.0, 'in'), (13, 4.0, 'right'), (14, 2.5, 'in'), (15, 3.0, 'left'), (16, 3.0, 'in'),
         (17, 3.5, 'settle'), (18, 3.0, 'in'), (19, 4.0, 'right'), (20, 3.0, 'in'), (21, 3.0, 'left'),
         (22, 3.0, 'in'), (23, 4.0, 'in'), (24, 4.0, 'settle'), (25, 3.0, 'in'), (26, 3.5, 'left'),
         (27, 5.0, 'in')]
AMP = 0.07          # max extra scale, so 1.07 never passes 1.08
DRIFT = 0.05        # lateral drift as a fraction of the plate width


def ease(t):
    return t * t * (3 - 2 * t)


def crop_for(n, t, move, cx=0.5, cy=0.5):
    """-> (x0, y0, x1, y1) on the plate, always inside it"""
    u = ease(min(1.0, max(0.0, t)))
    if move == 'detail':
        s = 1.45 + 0.04 * u
    else:
        s = 1.0 + AMP * u if move == 'in' else (1.0 + AMP if move == 'settle' else 1.0 + AMP * 0.6)
    if move == 'settle':
        s = 1.0 + AMP * (1.0 - u)
    w, h = PW / s, PH / s
    cx, cy = cx * PW, cy * PH
    if move == 'left':
        cx = cx + (0.5 - u) * DRIFT * PW
    elif move == 'right':
        cx = cx - (0.5 - u) * DRIFT * PW
    x0 = min(max(0.0, cx - w / 2.0), PW - w)
    y0 = min(max(0.0, cy - h / 2.0), PH - h)
    return x0, y0, x0 + w, y0 + h


def shots_from(path):
    """re-timing lives in data, not in this file: a JSON list of [plate, seconds, move]"""
    import json
    return [tuple(x) for x in json.load(open(path))]


def main():
    global SHOTS, OUT
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        SHOTS = shots_from(sys.argv[1])
        print('shots from', sys.argv[1], len(SHOTS))
    if len(sys.argv) > 2:
        OUT = sys.argv[2]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ff = '/opt/instinct/media/bin/ffmpeg'
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (OW, OH), '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                          '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', OUT],
                         stdin=subprocess.PIPE)
    total = 0
    for sh in SHOTS:
        n, dur, move = sh[0], sh[1], sh[2]
        cx, cy = (sh[3], sh[4]) if len(sh) > 4 else (0.5, 0.5)
        im = Image.open(os.path.join(PL, 'reference', '%02d.webp' % n)).convert('RGB')
        nf = int(round(dur * FPS))
        for i in range(nf):
            box = crop_for(n, i / max(1, nf - 1), move, cx, cy)
            fr = im.resize((OW, OH), Image.BICUBIC, box=tuple(int(round(v)) for v in box))
            p.stdin.write(np.asarray(fr, np.uint8).tobytes())
        total += dur
        print('panel %02d %.1fs %s' % (n, dur, move), flush=True)
    p.stdin.close()
    p.wait()
    print('wrote', OUT, '%.1fs' % total, int(round(total * FPS)), 'frames')


if __name__ == '__main__':
    main()
