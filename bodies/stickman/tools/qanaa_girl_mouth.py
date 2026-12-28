#!/usr/bin/env python3
"""Her mouth, as a head layer the engine already knows how to use.

head.py composites <view>_mouth_<state>.png from the same folder as the head layer, on the same
canvas, so a mouth is a new data file and nothing in the engine changes. The shape and the colours
are the announcer's family (his ink, his dark browns; no pink, no red), sized off her own face box:
closed at rest, half and open for the narration envelope.

    python tools/qanaa_girl_mouth.py        # writes characters/slim/head_girl/*_mouth_*.png
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

HEAD = os.path.join(ROOT, 'characters', 'slim', 'head_girl')
INK = (26, 20, 16)
DARK = (54, 33, 26)
DEEP = (34, 22, 18)

# where his mouth sits inside her face box, read off his plates: (u across, v down)
AT = {'side': (0.19, 0.47), 'front': (0.50, 0.74), 'back': (0.50, 0.74)}
WIDTH = 0.175          # mouth width as a share of the face box width, from his plates
HEIGHT = {'closed': 0.055, 'half': 0.16, 'open': 0.30}   # as a share of the face box height


def face_box(rgba):
    """her face: the orange skin in the layer"""
    rgb = rgba[..., :3].astype(int); a = rgba[..., 3] > 40
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    m = a & (r > 170) & (g > 90) & (g < 200) & (b < 110)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise RuntimeError('no face found')
    i = 1 + np.argmax(st[1:, 4])
    x, y, w, h = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
    return x, y, w, h


def draw(view, state, canvas_wh):
    w, h = canvas_wh
    layer = np.zeros((h, w, 4), np.uint8)
    im = np.array(Image.open(os.path.join(HEAD, view + '_head.png')).convert('RGBA'))
    fx, fy, fw, fh = face_box(im)
    u, v = AT[view]
    cx, cy = fx + u * fw, fy + v * fh
    mw = WIDTH * fw
    mh = max(4.0, HEIGHT[state] * fh)
    if state == 'closed':
        # his closed mouth: one soft dark lens, no line thicker than his ink
        pts = []
        for i in range(40):
            t = 2 * np.pi * i / 40
            pts.append((cx + np.cos(t) * mw / 2, cy + np.sin(t) * mh / 2 * 0.55))
        cv2.fillPoly(layer, [np.array(pts, np.int32)], (*DARK, 255), cv2.LINE_AA)
        cv2.polylines(layer, [np.array(pts, np.int32)], True, (*INK, 255), max(2, int(fw * 0.012)), cv2.LINE_AA)
        return layer
    # open: his dark interior, one ink edge, a slightly deeper floor
    x0, x1 = cx - mw / 2, cx + mw / 2
    y0, y1 = cy - mh / 2, cy + mh / 2
    pts = np.array([[x0, y0 + mh * 0.18], [x0 + mw * 0.18, y0], [x1 - mw * 0.18, y0], [x1, y0 + mh * 0.18],
                    [x1 - mw * 0.10, y1], [x0 + mw * 0.10, y1]], np.int32)
    cv2.fillPoly(layer, [pts], (*DARK, 255), cv2.LINE_AA)
    cv2.fillPoly(layer, [np.array([[x0 + mw * .12, y1 - mh * .30], [x1 - mw * .12, y1 - mh * .30],
                                   [x1 - mw * .10, y1], [x0 + mw * .10, y1]], np.int32)], (*DEEP, 255), cv2.LINE_AA)
    cv2.polylines(layer, [pts], True, (*INK, 255), max(2, int(fw * 0.012)), cv2.LINE_AA)
    return layer


def build():
    for view in ('front', 'side', 'back'):
        p = os.path.join(HEAD, view + '_head.png')
        if not os.path.exists(p):
            continue
        im = Image.open(p)
        for state in ('closed', 'half', 'open'):
            lay = draw(view, state, im.size)
            Image.fromarray(lay).save(os.path.join(HEAD, '%s_mouth_%s.png' % (view, state)))
        print(view, im.size, 'face', face_box(np.array(im.convert('RGBA'))))


if __name__ == '__main__':
    build()
