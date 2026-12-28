#!/usr/bin/env python3
"""The hand question at true character scale, in the room, both ways.

Renders one walk frame at 1280x720 twice (engine mitten / drawn hand layer), keeps a 1:1 crop of
each and a 3x zoom of the same hand box, and stacks them so the choice can be made on pixels.

    python tools/qanaa_hands_scale.py -> out/qanaa/hands_scale.png
"""
import os, sys
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qanaa_20s as Q
from qanaa_hands import render_rgba
from stickman import pose, motion
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(Q.ROOT, 'out', 'qanaa', 'hands_scale.png')


def main():
    Q.SS = 1; Q.OW, Q.OH = 1280, 720
    bg0 = Q.cover(os.path.join(Q.ROOT, '..', '..', 'films', 'qanaa', 'plates', 'background_no_girl', '04.webp'))
    mot = motion.load('walk_slow'); v = Q.fit_speed(mot)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
    rows = []
    for t in (3.2, 4.7):
        O = pose.at(mot, 'side', (t / mot['period_s']) % 1.0)
        x = 435.0 + v * (t - 2.2)
        panels = []
        for hands in (False, True):
            bg = bg0.copy()
            img, a = render_rgba(O, hands=hands)
            Q.stamp(bg, img, a, x, Q.GROUND)
            fr = bg if bg.shape[1] == Q.OW else cv2.resize(bg, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)
            panels.append(fr)
        ref = cv2.resize(bg0, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)
        # the hand box, taken from the character's own bounding box in the stamped frame
        diff = np.abs(panels[0].astype(np.int16) - ref.astype(np.int16)).max(axis=2) > 12
        ys, xs = np.where(diff)
        cx = (xs.min() + xs.max()) // 2
        h0, h1 = ys.min(), ys.max()
        box = (cx - 70, int(h0 + 0.42 * (h1 - h0)), cx + 70, int(h0 + 0.72 * (h1 - h0)))
        strip = []
        for i, fr in enumerate(panels):
            crop = fr[box[1]:box[3], box[0]:box[2]]
            full = cv2.resize(fr[300:700, box[0] - 60:box[0] + 300], (360, 400), interpolation=cv2.INTER_AREA)
            zoom = cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
            strip.append((full, zoom))
        H = max(s[0].shape[0] for s in strip) + max(s[1].shape[0] for s in strip) + 60
        W = sum(s[0].shape[1] + s[1].shape[1] for s in strip) + 90
        canvas = np.full((H, W, 3), 22, np.uint8)
        xx = 20
        for i, (full, zoom) in enumerate(strip):
            canvas[36:36 + full.shape[0], xx:xx + full.shape[1]] = full
            zx = xx + full.shape[1] + 20
            canvas[36:36 + zoom.shape[0], zx:zx + zoom.shape[1]] = zoom
            xx = zx + zoom.shape[1] + 30
        pil = Image.fromarray(canvas[..., ::-1]); d = ImageDraw.Draw(pil)
        d.text((20, 8), 't=%.1fs   1:1 crop                         3x zoom of the hand box' % t, font=font, fill=(235, 235, 235))
        d.text((24, 36 + strip[0][0].shape[0] + 12), 'engine mitten', font=font, fill=(235, 235, 235))
        d.text((24 + strip[0][0].shape[1] + strip[0][1].shape[1] + 50, 36 + strip[0][0].shape[0] + 12),
               'drawn hand layer', font=font, fill=(235, 235, 235))
        rows.append(np.asarray(pil)[:, :, ::-1].copy())
    W = max(r.shape[1] for r in rows); H = sum(r.shape[0] for r in rows) + 10
    out = np.full((H, W, 3), 22, np.uint8); y = 0
    for r in rows:
        out[y:y + r.shape[0], :r.shape[1]] = r; y += r.shape[0] + 10
    cv2.imwrite(OUT, out)
    print('wrote', OUT, out.shape)


if __name__ == '__main__':
    main()
