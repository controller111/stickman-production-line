#!/usr/bin/env python3
"""One still of a head on the body in every outfit the line can dress it in.

    python tools/om_wardrobe.py [--expression neutral] [--out /downloads/om_wardrobe.png]

The wardrobe is read from characters/slim/outfits.json; nothing is invented here. A head is
mounted through om_mount, so the sheet that arrives next is a head swap, not a build.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import om_mount as M
import qanaa_test_film as F
import qanaa_20s as Q
from stickman import pose, head as headlib

INSTALL = F.INSTALL
PAD = F.PAD
CROP0 = {v: tuple(headlib.CROP[v]) for v in ('front', 'side', 'back')}
WARDROBE = os.path.join(ROOT, 'characters', 'slim', 'outfits.json')
PYJAMA = os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json')
W, H = F.W, F.H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--expression', default='neutral')
    ap.add_argument('--out', default='/downloads/om_wardrobe.png')
    a = ap.parse_args()

    Q.SS = 1
    Q.OW, Q.OH = W, H
    Q.HPX = 1150

    saved = {}
    for nm in os.listdir(INSTALL):
        if nm.endswith('.png'):
            saved[nm] = Image.open(os.path.join(INSTALL, nm)).convert('RGBA')
    for nm in os.listdir(INSTALL):
        if nm.endswith('.png') and ('_mouth_' in nm or '_hair' in nm):
            p = os.path.join(INSTALL, nm)
            im = Image.open(p)
            size = ((M.CANVAS[0] + 2 * PAD, M.CANVAS[1] + 2 * PAD) if '_mouth_' in nm else im.size)
            Image.new('RGBA', size, (0, 0, 0, 0)).save(p)

    base = M.mount(a.expression, 'front')
    cv = Image.new('RGBA', (base.width + 2 * PAD, base.height + 2 * PAD), (0, 0, 0, 0))
    cv.alpha_composite(base, (PAD, PAD))
    cv.save(os.path.join(INSTALL, 'front_head.png'))
    c = CROP0['front']
    headlib.CROP['front'] = (c[0] - PAD, c[1] - PAD, c[2], c[3])
    headlib._c.clear()

    fits = json.load(open(WARDROBE))
    names = [n for n in fits if not n.startswith('_')]
    tiles, skipped = [], []
    for nm in names:
        fit = dict(fits[nm])
        fit.setdefault('puffy', False)
        Q.PYJ = fit
        try:
            img, al = Q.render_rgba(pose.standing('front'), tint=False)
        except Exception as e:
            skipped.append((nm, str(e)[:60]))
            continue
        bg = F.bg_frame()
        from om_film_30s import place
        place(bg, img, al, W / 2, 1900, s=1.0)
        tiles.append((nm, Image.fromarray(bg).resize((300, 533), Image.LANCZOS)))

    for nm, im in saved.items():
        im.save(os.path.join(INSTALL, nm))
    for v in ('front', 'side', 'back'):
        headlib.CROP[v] = CROP0[v]
    headlib._c.clear()

    cols = 6
    rows = max(1, (len(tiles) + cols - 1) // cols)
    sheet = Image.new('RGB', (300 * cols, 533 * rows), (255, 255, 255))
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    for i, (nm, im) in enumerate(tiles):
        x, y = (i % cols) * 300, (i // cols) * 533
        sheet.paste(im, (x, y))
        d.rectangle([x, y, x + 299, y + 532], outline=(210, 210, 210))
        d.text((x + 6, y + 6), nm, fill=(0, 0, 0))
    sheet.save(a.out)
    print('outfits rendered', len(tiles), 'skipped', skipped)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
