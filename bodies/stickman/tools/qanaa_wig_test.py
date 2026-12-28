#!/usr/bin/env python3
"""His three views beside our head wearing his wig, cut and scaled, at one scale."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
import qanaa_heads as Q

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out', 'qanaa', 'wig_test.png')
SHEET = os.path.join(Q.ROOT, 'films', 'qanaa', 'assets', 'girl_turnaround_3views.jpg')
meas = json.load(open(os.path.join(Q.WIG, 'measure.json')))
s = Q._face_box(Q.base_layer('front'))['w'] / float(meas['front']['face_w'])
src = Image.open(SHEET).convert('RGBA')
rows = []
for view in ('front', 'side', 'back'):
    ours = Q.compose([Q.base_layer(view), Q.hair_cut_layer(view), Q.ears_layer(view)]
                     + ([Q.eyes_layer('girl', view), Q.mouth_layer('neutral', view)] if view != 'back' else []))
    m = meas[view]
    bx0, by0, bx1, by1 = m['bbox']
    pad = 40
    his = src.crop((max(0, bx0 - pad), max(0, by0 - pad), bx1 + pad, by1 + pad))
    his = his.resize((int(his.width * s), int(his.height * s)), Image.LANCZOS)
    W = ours.width + his.width + 30
    H = max(ours.height, his.height)
    row = Image.new('RGBA', (W, H), (255, 255, 255, 255))
    row.alpha_composite(his, (0, 0))
    row.alpha_composite(ours, (his.width + 30, 0))
    rows.append(row)
W = sum(r.width for r in rows) + 60
H = max(r.height for r in rows) + 30
sheet = Image.new('RGBA', (W, H), (255, 255, 255, 255))
x = 0
for r in rows:
    sheet.alpha_composite(r, (x, 30))
    x += r.width + 30
os.makedirs(os.path.dirname(OUT), exist_ok=True)
sheet.convert('RGB').save(OUT)
print('wrote', OUT, sheet.size, 'scale', round(s, 3))
