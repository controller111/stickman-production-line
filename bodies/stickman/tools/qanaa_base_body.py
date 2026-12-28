#!/usr/bin/env python3
"""The base character: the engine's bare stick-man body with the head's base on it.

No clothes, no wig, no face parts. The body is draw.character with outfit 'base', which is the
engine's own bare body, and the head is the base head - the adopted head's bare layer, the same
canvas the installed head layer has, so the chin pivot in spec.json puts it on the neck exactly
where the dressed head sits. head.py is pointed at a temporary folder holding those bare layers,
so nothing in characters/slim/head is touched and nothing in stickman/ is edited.

    python tools/qanaa_base_body.py -> out/qanaa/base_body_{front,side,back}.png
                                      out/qanaa/base_body_sheet.png
"""
import os, sys, json, shutil, tempfile
import numpy as np, cv2
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stickman import pose, draw, head as headlib

OUT = os.path.join(ROOT, 'out', 'qanaa')
BASE = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head', 'bare')
VIEWS = ('front', 'side', 'back')
W, H, SS = 620, 900, 2
HPX = 640
GROUND = 840            # the same ground line for all three
BG = (255, 255, 255)


def frame(view, tmp):
    headlib.DIR = tmp
    headlib._c.clear()
    img = np.full((H * SS, W * SS, 3), BG, np.uint8)
    draw.character(img, pose.standing(view), 'base', (W * SS / 2, GROUND * SS), HPX * SS, None)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def sheet(tiles):
    pad, lab = 16, 34
    w = sum(t.shape[1] for _, t in tiles) + pad * (len(tiles) + 1)
    h = max(t.shape[0] for _, t in tiles) + pad * 2 + lab
    out = Image.new('RGB', (w, h), (255, 255, 255))
    d = ImageDraw.Draw(out); x = pad
    for name, t in tiles:
        d.text((x + 4, 8), name, fill=(0, 0, 0))
        out.paste(Image.fromarray(t), (x, pad + lab))
        x += t.shape[1] + pad
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix='headbase_')
    for v in VIEWS:
        shutil.copy(os.path.join(BASE, v + '_head.png'), os.path.join(tmp, v + '_head.png'))
    tiles = []
    for v in VIEWS:
        im = frame(v, tmp)
        cv2.imwrite(os.path.join(OUT, 'base_body_%s.png' % v), im[:, :, ::-1])
        ink = (im.max(2) < 250)
        ys, xs = np.where(ink)
        print('%-6s ink x %d..%d  y %d..%d  (top %d, bottom %d)' %
              (v, xs.min(), xs.max(), ys.min(), ys.max(), ys.min(), ys.max()))
        tiles.append((v.upper(), im))
    s = sheet(tiles)
    s.save(os.path.join(OUT, 'base_body_sheet.png'))
    print('sheet', s.size)
    shutil.rmtree(tmp)


if __name__ == '__main__':
    main()
