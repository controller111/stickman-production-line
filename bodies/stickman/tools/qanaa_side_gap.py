#!/usr/bin/env python3
"""close the gap the side cut leaves beside the engine's own hair at the crown.

In the side view the flat background shows through a slit between the ponytail cut and the hair the
head layer already draws: the cut's edge and the drawn hair do not meet, and on frame 60 of the test
film that slit reads as a light crack running down from the crown. The cut is grown by GROW px into
that gap, and the new pixels take the colour of the hair nearest them, so nothing of his painting
moves - the cut keeps every pixel it had and gains only the ground the crack sat on.

    python tools/qanaa_side_gap.py -> films/qanaa/assets/wig_ref/hair_side_filled.png
"""
import os
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_ref', 'hair_side_clean.png')
DST = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_ref', 'hair_side_filled.png')
GROW = 14          # px in the cut's own scale


def main():
    a = np.array(Image.open(SRC).convert('RGBA')).copy()
    al = (a[..., 3] >= 128).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GROW + 1, 2 * GROW + 1))
    grown = cv2.dilate(al, k)
    new = (grown > 0) & (al == 0)
    rgb = cv2.inpaint(a[..., :3], new.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    a[..., :3] = rgb
    a[..., 3] = np.where(grown > 0, 255, 0).astype(np.uint8)
    out = Image.fromarray(a)
    out.save(DST)
    print('grew the cut by %d px: %d -> %d opaque, %d px added'
          % (GROW, int(al.sum()), int((a[..., 3] > 0).sum()), int(new.sum())))


main()
