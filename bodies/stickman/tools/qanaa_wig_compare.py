#!/usr/bin/env python3
"""Our head wearing his wig, laid beside his own reference at the same head size, three views.

His reference is the sheet he sent at 10:29 (2048x1152, front/side/back in thirds). Each row is
his view on the left and ours on the right, scaled so the FACE box is the same width in both, so
the two can be compared without moving the eyes. Each row carries the measured numbers.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import qanaa_heads as Q

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'out', 'qanaa', 'wig_compare.png')
REF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'films', 'qanaa', 'assets', 'source', 'card_wig_ref.jpg')
THIRDS = {'front': (0, 683), 'side': (683, 1366), 'back': (1366, 2048)}
HIS_FACE_BACK = (1606, 190, 1850, 523)


def ours(view):
    layers = [Q.base_layer(view), Q.hair_cut_layer(view), Q.ears_layer(view)]
    if view != 'back':
        layers += [Q.eyes_layer('girl', view), Q.mouth_layer('neutral', view)]
    return Q.compose(layers)


def measure(im):
    a = np.asarray(im.convert('RGB')).astype(int)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    skin = (R > 170) & (G > 110) & (G < 190) & (B < 110) & (R - B > 90)
    hair = (R > 25) & (R < 135) & (G > 8) & (G < 95) & (B < 80) & (R - B > 20)
    o = {}
    for k, m in (('skin', skin), ('hair', hair)):
        ys, xs = np.nonzero(m)
        o[k] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    sk, ha = o['skin'], o['hair']
    fw, fh = float(sk[2] - sk[0]), float(sk[3] - sk[1])
    return (ha[2] - ha[0]) / fw, (sk[1] - ha[1]) / fh, (ha[3] - sk[3]) / fh


def main():
    ref = Image.open(REF).convert('RGB')
    rows = []
    for view in ('front', 'side', 'back'):
        o = ours(view).convert('RGBA')
        fb = Q._face_box(Q.base_layer(view))
        x0, x1 = THIRDS[view]
        his = ref.crop((x0, 0, x1, ref.height))
        fx0, fy0, fx1, fy1 = HIS_FACE_BACK if view == 'back' else Q.HIS_FACE[view]
        s = fb['w'] / (174.4 if view == 'back' else float(fx1 - fx0))
        his = his.resize((int(his.width * s), int(his.height * s)), Image.LANCZOS)
        dy = fb['y0'] - int(fy0 * s)
        HEAD = 46
        H = max(o.height, his.height + max(0, dy)) + HEAD + 10
        row = Image.new('RGB', (his.width + o.width + 60, H), (255, 255, 255))
        row.paste(his, (0, HEAD + max(0, dy)))
        row.paste(o, (his.width + 60, HEAD), o)
        d = ImageDraw.Draw(row)
        hm, om = measure(his), measure(o)
        d.text((10, 6), '%s   HIS sheet: hair/face %.2f, above %.2f, below %.2f' % ((view,) + hm), fill=(0, 0, 0))
        d.text((his.width + 70, 6), 'OURS: %.2f, above %.2f, below %.2f' % om, fill=(0, 0, 0))
        d.line([(0, HEAD - 4), (row.width, HEAD - 4)], fill=(190, 190, 190))
        d.text((10, HEAD + 4), 'his', fill=(150, 0, 0))
        d.text((his.width + 70, HEAD + 4), 'ours', fill=(0, 80, 150))
        rows.append(row)
    W = sum(r.width for r in rows) + 40
    H = max(r.height for r in rows)
    sheet = Image.new('RGB', (W, H), (255, 255, 255))
    x = 0
    for r in rows:
        sheet.paste(r, (x, 0)); x += r.width + 20
    sheet.save(OUT)
    print('wrote', OUT, sheet.size)


if __name__ == '__main__':
    main()
