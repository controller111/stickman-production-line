#!/usr/bin/env python3
"""His adopted head on the engine's body.

The head layer in characters/slim/head is his head; spec.json now carries his chin centre as the
head pivot, so head.py places it where the old square head sat. Nothing in stickman/ is edited:
this tool only calls draw.character.

    python tools/qanaa_head_on_body.py -> out/qanaa/head_on_body_{front,side}.png
"""
import os, sys
import numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stickman import pose, draw

OUT = os.path.join(ROOT, 'out', 'qanaa')
W, H, SS = 900, 1000, 2
BG = (232, 240, 248)


def frame(view, mouth='open', outfit='base'):
    img = np.full((H * SS, W * SS, 3), BG, np.uint8)
    draw.character(img, pose.standing(view), outfit, (W * SS / 2, (H - 40) * SS), 640 * SS, mouth)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]


def main():
    os.makedirs(OUT, exist_ok=True)
    for view in ('front', 'side'):
        im = frame(view)
        cv2.imwrite(os.path.join(OUT, 'head_on_body_%s.png' % view), im)
        print(view, im.shape)


if __name__ == '__main__':
    main()
