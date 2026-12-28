#!/usr/bin/env python3
"""One frame, three neck widths, side by side - the same frame the film's scene 2 shows at 2.5 s.

Everything is the film's own code path: the same angry head at the same point of the acted anger,
the same pose, the same size, the same stamp. The only thing that differs between the three is
stickman.draw's W_NECK, which comes from spec.json's skin.neck_width. Nothing is written to spec.json
here; the value is overridden in the module for the render, so the comparison is honest and repeatable.

    python tools/qanaa_neck_widths.py -> out/qanaa/neck_widths.png
"""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qanaa_test_film as F
import qanaa_20s as Q
from stickman import pose, draw as D

WIDTHS = [0.048, 0.064, 0.080]
FRAME_I = 60                      # scene 2's frame 60, which is frame 180 of the film
OUT = os.path.join(ROOT, 'out', 'qanaa', 'neck_widths.png')
CROP = (250, 240, 900, 1000)      # head and shoulders, same for all three


def frame(width):
    D.W_NECK = width
    p = FRAME_I / (F.CUT - 1)
    brow_dy = F.FILM['brow_press_px'] * min(1.0, p / 0.30)
    if p > 0.80:
        brow_dy -= F.FILM['brow_release_px'] * (p - 0.80) / 0.20
    eye_squash = 1.0 - F.FILM['eye_squash'] * min(1.0, p / 0.35)
    base = F.angry_head(brow_dy=brow_dy, eye_squash=eye_squash, eye_dy=brow_dy * F.FILM['eye_follow'])
    F.head_layer('front', base).save(os.path.join(F.INSTALL, 'front_head.png'))
    F.use()
    O = dict(pose.standing('front'))
    O['torso'] = O.get('torso', 0.0) + 1.8 * np.sin(2 * np.pi * p * 2.0)
    O['head'] = O.get('head', 0.0) + 2.5 * np.sin(2 * np.pi * p * 1.5 + 0.5)
    Q.HPX = 1500
    img, a = Q.render_rgba(O, tint=False)
    bg = F.bg_frame()
    F.stamp_centred(bg, img, a, F.W / 2, 1840)
    return bg


def main():
    Q.SS = 1; Q.OW, Q.OH = F.W, F.H
    Q.PYJ = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json')))
    F.prepare(); F.install('angry')
    old = D.W_NECK
    tiles = []
    for w in WIDTHS:
        im = Image.fromarray(frame(w)).crop(CROP)   # bg_frame is RGB
        ImageDraw.Draw(im).text((10, 10), 'neck_width %.3f  (%d px)' % (w, round(w * 1500)), fill=(0, 0, 0))
        tiles.append(im)
    D.W_NECK = old
    F.restore()
    out = Image.new('RGB', (sum(t.width for t in tiles) + 20 * (len(tiles) - 1), max(t.height for t in tiles)), (255, 255, 255))
    x = 0
    for t in tiles:
        out.paste(t, (x, 0)); x += t.width + 20
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.save(OUT)
    print('wrote', OUT, out.size)


if __name__ == '__main__':
    main()
