#!/usr/bin/env python3
"""His painted front hair, with the head box and the two ears taken out by colour.

front.png is a cut of the head region: his painted hair, plus a white box frame with a dark edge,
plus the outline of both ears. Dropping the cut threw his painting away and left flat fills, so the
cut stays and only the parts that are not hair come off:

  - light neutral pixels (min channel > 140, spread < 30) - the box's white frame, which is drawn at
    full alpha and sits around the hair
  - neutral dark pixels (max < 140, spread < 18) - the box's edge and the ear outlines. His hair is
    never neutral: its browns run r-g 40+, g-b 25+ at every shade, so the spread test cannot reach it
  - anything left that is not one of the two largest components: the box corners and specks. The two
    largest are the hair mass and the long lock that hangs from its lower left, and both are his.

    python tools/qanaa_hair_front_painted.py -> films/qanaa/assets/wig_ref/front_painted.png
"""
import os
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_ref', 'front.png')
REACH = 3.5      # px: how far from the painted body a pixel may sit and still be hair
MIN_COMPONENT = 1000   # px: below this a structure is a leftover dash, not one of his two paintings
LOCK_LIFT = 24    # px in the cut's own scale: the lock's cut top edge goes behind the head
DST = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_ref', 'front_painted.png')


def main():
    a = np.array(Image.open(SRC).convert('RGBA')).copy()
    rgb = a[..., :3].astype(int)
    mx, mn = rgb.max(2), rgb.min(2)
    light = (mn > 140) & ((mx - mn) < 30)
    neutral_dark = (mx < 140) & ((mx - mn) < 18)
    al = np.where(light | neutral_dark, 0, a[..., 3]).astype(np.uint8)
    al = np.where(al >= 110, 255, 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats((al > 0).astype(np.uint8), 8)
    order = np.argsort(st[1:, 4])[::-1]
    keep = [1 + int(order[0]), 1 + int(order[1])]
    mass = keep[0]                     # the hair mass: the only structure the stroke pass touches
    al = np.where(np.isin(lab, keep), 255, 0).astype(np.uint8)

    # The head-region cut still carries his head's outline and both ear outlines: thin 1-2 px strokes
    # that touch the hair mass, so they survived the colour key and the component filter. Mounted on
    # the head they draw a second outline beside the head's own, with a sliver of orange between them.
    # They are strokes, not painting: a 3x3 opening takes 1-2 px structures out and leaves the painted
    # body and the strands, which are 3 px and wider. Applied to the mass only; the lock keeps every
    # pixel it has.
    # The strokes are thin and the hair is thick, so thickness decides. Distance to the nearest
    # transparent pixel is half the local ink thickness: the painted body reads 2.5 px and more, his
    # head outline and the ear outlines read 1 to 2. Keep the thick body, then keep every pixel
    # within REACH px of it - that holds the body exactly as painted, while the strokes, which run
    # down both sides of the head away from it, go. Applied to the hair mass only: the long lock is a
    # separate structure with a clean edge of his own and keeps every pixel it has.
    thick = (cv2.distanceTransform((al > 0).astype(np.uint8), cv2.DIST_L2, 5) >= 2.5).astype(np.uint8)
    reach = cv2.distanceTransform(1 - thick, cv2.DIST_L2, 5)
    before = int((al > 0).sum())
    al = np.where((lab == mass) & (al > 0) & (reach > REACH), 0, al).astype(np.uint8)

    # Where the strokes touched the hair they held on by a 1 px bridge, and the pass above cuts the
    # bridge: what is left of them are dashes of 50 to 130 px standing beside the head, which read as
    # a broken second outline on the ear and the jaw. His painted structures are three orders of
    # magnitude bigger - the mass is 68,000 px and the lock 11,700 - so a size floor takes the dashes
    # and leaves every painted pixel of both.
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats((al > 0).astype(np.uint8), 8)
    big = [i for i in range(1, n2) if st2[i][4] >= MIN_COMPONENT]
    al = np.where(np.isin(lab2, big), al, 0).astype(np.uint8)
    a[..., 3] = al

    # The lock's top edge is a straight cut across the hair, and on the head it landed a few px below
    # the chin, so the edge showed as a flat brown rim floating under the jaw. Lifting the lock as a
    # whole tucks that edge behind the head and keeps every pixel of it exactly as drawn; nothing is
    # redrawn, shortened or resampled.
    if len(big) > 1:
        lock = min(big, key=lambda i: st2[i][4])
        m = lab2 == lock
        ys, xs = np.nonzero(m)
        sub = a[ys, xs].copy()
        a[ys, xs] = 0
        a[ys - LOCK_LIFT, xs] = sub
    hem = before - int((a[..., 3] > 0).sum())
    al = a[..., 3]
    out = Image.fromarray(a).crop(Image.fromarray(al).getbbox())
    out.save(DST)
    print('px outside the hair silhouette removed', hem)
    print('opaque px left', int((np.array(out)[..., 3] > 0).sum()), 'cut', out.size)
    print('removed light %d, neutral dark %d, kept components %s'
          % (int(light.sum()), int(neutral_dark.sum()), [(int(st[i, 4]), tuple(int(v) for v in st[i, :4])) for i in keep]))
    print('wrote', DST, out.size, 'opaque', int((np.array(out)[..., 3] > 0).sum()))


if __name__ == '__main__':
    main()
