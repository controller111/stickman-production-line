#!/usr/bin/env python3
"""Take the pale keyline off his head art, once, on the art itself.

His head PNGs carry a 1-3 px near-white halo sitting outside the black outline: it shows as a pale
strip under the chin, a white border round each ear tab, a pale seam where the ponytail meets the
head, and a pale line up each jaw. In his card the orange runs straight into the black outline and
there is no halo, so the halo is a keyline left by the cut, not a colour he chose.

The rule is a colour key, not a hand edit: pale means min channel > 140 with a channel spread under
40, and every such pixel in the bare head art loses its alpha. His orange (255,157,8, spread 247) and
his black outline (spread < 10) both fail the test, so neither is touched, and the bare head art has
nothing white inside it that is meant to stay - his eye whites, teeth and mouth art are separate
layers mounted on top of it, and they are not this file.

Runs on films/qanaa/assets/adopted_head/{front,side,back}_head.png, keeping the untouched original as
*_head_raw.png, so every view, every expression and every mouth layer inherits the fix.

    python tools/qanaa_head_keyline.py
"""
import os, shutil
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head')


def clean_one(path):
    raw = path.replace('_head.png', '_head_raw.png')
    if not os.path.exists(raw):
        shutil.copy2(path, raw)
    a = np.array(Image.open(raw).convert('RGBA')).copy()
    rgb = a[..., :3].astype(int)
    mx, mn = rgb.max(2), rgb.min(2)
    op = a[..., 3] > 0
    pale = (mn > 140) & ((mx - mn) < 40) & op
    kill = pale
    a[..., 3] = np.where(kill, 0, a[..., 3])
    Image.fromarray(a).save(path)
    return int(kill.sum()), int(pale.sum())


def main():
    total = 0
    for view in ('front', 'side', 'back'):
        p = os.path.join(A, view + '_head.png')
        killed, pale = clean_one(p)
        total += killed
        print('%-6s pale %4d -> removed %4d  (%s)' % (view, pale, killed, p))
    print('total pale pixels removed', total)


if __name__ == '__main__':
    main()
