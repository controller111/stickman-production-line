#!/usr/bin/env python3
"""Find where the side head has to sit so the neck comes up under the ear.

The head art is placed by headlib.CROP, so the offset is tested there: the art never moves, only
the crop origin, which is the same knob the engine uses for the installed head.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import qanaa_20s as Q
import girl_proof as G
from stickman import pose, head as headlib

INSTALL = os.path.join(ROOT, 'characters', 'slim', 'head')
PL = os.path.join(REPO, 'films', 'qanaa', 'plates')
OFFSETS = [0, -30, -60, -90]


def main():
    Q.SS = 1
    Q.OW, Q.OH = 1280, 720
    Q.PYJ = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json')))
    Q.PYJ['puffy'] = True
    saved = G.blank()
    art, k = G.head_art(5, 1)
    G.install('side', art)
    base = headlib.CROP['side']
    Q.HPX = 880.0 * 1280.0 / 2048.0
    tiles = []
    for off in OFFSETS:
        headlib.CROP['side'] = (base[0] + off, base[1], base[2], base[3])
        headlib._c.clear()
        img, al = Q.render_rgba(pose.standing('side'), tint=False)
        bg = np.asarray(Image.open(os.path.join(PL, 'background_no_girl', '01.webp')).convert('RGB')
                        .resize((1280, 720), Image.LANCZOS)).copy()
        x, y = 800.0 * 1280 / 2048, 1039.0 * 1280 / 2048
        px, py = int(round(x - img.shape[1] / 2)), int(round(y - img.shape[0] * 0.88))
        x0, y0 = max(0, px), max(0, py)
        x1, y1 = min(1280, px + img.shape[1]), min(720, py + img.shape[0])
        sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
        a2 = (al[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
        bg[y0:y1, x0:x1] = (sub * a2 + bg[y0:y1, x0:x1] * (1 - a2)).astype(np.uint8)
        crop = Image.fromarray(bg).crop((360, 60, 700, 400)).resize((340, 340), Image.LANCZOS)
        d = ImageDraw.Draw(crop)
        d.line([(500 - 360, 0), (500 - 360, 340)], fill=(255, 0, 0), width=1)
        d.text((6, 6), 'offset %d' % off, fill=(255, 255, 0))
        tiles.append(crop)
    sheet = Image.new('RGB', (340 * len(tiles), 340), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, (340 * i, 0))
    sheet.save('/downloads/girl_side_pivot.png')
    for nm, im in saved.items():
        im.save(os.path.join(INSTALL, nm))
    headlib.CROP['side'] = base
    headlib._c.clear()
    print('written, offsets', OFFSETS)


if __name__ == '__main__':
    main()
