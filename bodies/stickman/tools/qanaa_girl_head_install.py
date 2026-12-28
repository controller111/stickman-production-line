#!/usr/bin/env python3
"""Put heads/square/girl where the engine reads a head, without touching any engine file.

Writes characters/slim/head_girl/{front,side,back}_head.png at the size the engine expects (the face
in characters/slim/head/front_head.png is 276 px wide, so the girl's 360 px head box scales by
276/360) and returns the headlib.CROP offsets that land her chin on the body's neck, taken from the
neck point in heads/square/girl/*.json.
"""
import os, json
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(ROOT))
SRC = os.path.join(REPO, 'heads', 'square', 'girl')
DST = os.path.join(ROOT, 'characters', 'slim', 'head_girl')
SPEC = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'spec.json')))
REF_FACE_W = 276.0
HEAD_W = 360.0


def install():
    os.makedirs(DST, exist_ok=True)
    f = REF_FACE_W / HEAD_W
    crop = {}
    for view in ('front', 'side', 'back'):
        im = Image.open(os.path.join(SRC, view + '.png')).convert('RGBA')
        im = im.resize((max(1, int(round(im.width * f))), max(1, int(round(im.height * f)))), Image.LANCZOS)
        im.save(os.path.join(DST, view + '_head.png'))
        neck = json.load(open(os.path.join(SRC, view + '.json')))['neck']
        px, py = SPEC['head_pivot_px'][view]
        crop[view] = (px - neck[0] * f, py - neck[1] * f)
    return crop, f


def apply(headlib):
    crop, f = install()
    headlib.DIR = DST
    for v, (cx, cy) in crop.items():
        headlib.CROP[v] = (cx, cy, headlib.CROP[v][2], headlib.CROP[v][3])
    return crop, f


if __name__ == '__main__':
    print(install())
