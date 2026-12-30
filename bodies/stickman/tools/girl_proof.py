#!/usr/bin/env python3
"""One proof frame of her head on the body at the film's real shot size.

The frame is the film's 1280x720 with her at the reference scale and place her plates fix
(hpx 880, pelvis x 800, sole y 1039 on a 2048 plate). The head comes from girl_mount, which sizes
every expression the same way; nothing is written into the repo's head folder.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import qanaa_20s as Q
import girl_mount as GM
from stickman import pose, head as headlib

PL = os.path.join(REPO, 'films', 'qanaa', 'plates')


def frame(row, col, plate='01', out='/downloads/girl_proof.png'):
    Q.SS = 1
    Q.OW, Q.OH = 1280, 720
    Q.PYJ = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json')))
    Q.PYJ['puffy'] = True
    view = GM.view_of_row(row)
    art, off, k = GM.mount(row, col)
    GM.install(view, art, off, headlib)
    K = 1280.0 / 2048.0
    Q.HPX = 880.0 * K
    O = pose.standing(view)
    img, al = Q.render_rgba(O, tint=False)
    bg = np.asarray(Image.open(os.path.join(PL, 'background_no_girl', plate + '.webp')).convert('RGB')
                    .resize((1280, 720), Image.LANCZOS)).copy()
    x, y = 800.0 * K, 1039.0 * K
    px, py = int(round(x - img.shape[1] / 2)), int(round(y - img.shape[0] * 0.88))
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(1280, px + img.shape[1]), min(720, py + img.shape[0])
    sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
    a2 = (al[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
    bg[y0:y1, x0:x1] = (sub * a2 + bg[y0:y1, x0:x1] * (1 - a2)).astype(np.uint8)
    Image.fromarray(bg).save(out)
    headlib._c.clear()
    print('%s: cell %d,%d %s, art %s, shift %s, k %.3f -> %s' % (
        view, row, col, GM.view_of_row(row), art.size, off, k, out))
    return out


if __name__ == '__main__':
    frame(1, 1, out='/downloads/girl_proof_front.png')
    frame(5, 1, out='/downloads/girl_proof_side.png')
