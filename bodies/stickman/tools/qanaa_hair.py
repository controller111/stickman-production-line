#!/usr/bin/env python3
"""The ponytail wig, one cut per view, with the placement rule that belongs to each cut.

The cut and the numbers travel together, because the same physical fit needs a different number
against a different cut: a piece cut from a bigger face lands at the same size with a smaller
scale, so there is no single scale for the three views.

  front         hair_side_clean.png's front twin: rebuilt from his own ponytail vector
                (films/qanaa/assets/wig_svg/front.png, the hair paths only) because the older
                front.png cut carried a copy of his head outline and both ears, which drew a
                second black line and a second pair of ear tabs over the head.
                His painted cut, front.png, with the head box and both ears taken out by colour by
                tools/qanaa_hair_front_painted.py - not the vector, which is a silhouette with flat
                fills and threw his painting away. What is left is his painted hair: the fringe, the
                strands and the long lock at its lower left. scale 1.16, offset in head px from the
                head's alpha-box top-left, set so the hair covers the head's rounded top corners with
                a margin and no orange shows above or beside it.
  back          his original cut at 1.16, placed by an explicit offset.
  side          hair_side_clean.png, rebuilt around the new head rather than the old square one.
                No pixel offset at all: the rule is the whole placement.
                  scale 0.68 of the cut's own size
                  dx = head width - hair width   (hair's outer right edge flush with the head's)
                  dy = -0.10 * hair height       (hair top a tenth of the hair above the head top)
                At 0.59 the old cut left the head's back and bottom showing around the hair, which
                reads as a second head behind the first.

The side cut arrives with a 1-2 px orange rim on its face edge, left over from the face; `trim_rim`
takes it off. It only removes warm bright pixels, which hair never is, so no hair is touched.
"""
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WIG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'wig_ref')

# view -> (cut file, scale, explicit offset in head px or None for the side rule, trim the rim)
# Only his rebuilt side cut carries the orange rim on its face edge; the front and back cuts are
# the reference cuts and keep their pixels exactly as they are.
HAIR = {
    'front': ('front_painted.png', 1.16, (-74.0, -74.0), False),
    'side': ('hair_side_filled.png', 0.68, None, True),
    'back': ('back.png', 1.16, (-1.2, -80.0), False),
}
SIDE_TOP = 0.10          # hair top this fraction of the hair's height above the head's top
# his hair browns sit at r 65-96, g 22-64, b 0-43: r/g are the passes' two thresholds
RIM = dict(r=140, g=80, b=115, er=110, eg=60, eb=105)


def trim_rim(img):
    """clean the cut's edge: a hard edge, no face colour bleeding in, no 1 px cracks, no rim.

    His rebuilt cut arrives with a soft, ragged mask. Three things show up on the head and none of
    them is hair: the head's own orange comes through the soft inner edge as a dotted line, the old
    background's orange sits in the outermost pixel ring, and the mask leaves 1 px cracks along the
    inner edge. The hair itself is dark brown everywhere (r 65-96, g 22-64, b 0-43), so none of the
    passes below can reach inside it:

      1. hard edge - alpha snaps to 0 or 255
      2. the outermost ring, the one touching the outside of the picture, comes off: that ring is
         where the cut's old background colour lives
      3. warm pixels within 2 px of an edge go - that is the face's colour, not hair
      4. a morphological close fills the 1 px cracks the mask leaves along the inner edge
    """
    import cv2
    src = np.array(img.convert('RGBA'))
    a = src.copy()
    al = np.where(a[..., 3] >= 128, 255, 0).astype(np.uint8)
    r, g, b = a[..., 0].astype(int), a[..., 1].astype(int), a[..., 2].astype(int)
    warm = (r > RIM['r']) & (g > RIM['g']) & (b < RIM['b'])
    k = np.ones((3, 3), np.uint8)

    # 2. outside of the picture, then the ring that touches it
    trans = (al == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(trans, 8)
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    outside = np.isin(lab, [i for i in border if i != 0])
    ring = (al > 0) & cv2.dilate(outside.astype(np.uint8), k, iterations=1).astype(bool)
    al = np.where(ring, 0, al).astype(np.uint8)

    for _ in range(2):
        solid = (al > 0).astype(np.uint8)
        near = cv2.dilate(solid, k, iterations=2).astype(bool)
        al = np.where(warm & (al > 0) & near, 0, al).astype(np.uint8)
        al = cv2.morphologyEx(al, cv2.MORPH_CLOSE, k)

    a[..., 3] = al
    changed = int(((al > 0) != (src[..., 3] >= 128)).sum())
    return Image.fromarray(a), changed


def fit(view, head_w, head_h, extra=1.0, trim=True, prep=None):
    """the cut, scaled and placed for a head of this size; returns (image, dx, dy, trimmed_px)

    `extra` is for callers that work in a magnified frame: the cut is resized once, by
    scale * extra, so the hair is never resampled twice, and the placement comes back in the
    caller's own units."""
    name, scale, off, rim = HAIR[view]
    hair = Image.open(os.path.join(WIG, name)).convert('RGBA')
    if prep is not None:
        hair = prep(hair)
    w, h = int(round(hair.width * scale * extra)), int(round(hair.height * scale * extra))
    hair = hair.resize((w, h), Image.LANCZOS)
    trimmed = 0
    if trim and rim:
        hair, trimmed = trim_rim(hair)
    if off is None:
        # the rule is about the cut's visible edges, so it is measured on the ink box, not on the
        # canvas the cut arrived on
        hair = hair.crop(hair.getbbox())
        w, h = hair.size
        dx, dy = head_w - w, -SIDE_TOP * h
    else:
        dx, dy = off[0] * extra, off[1] * extra
    return hair, float(dx), float(dy), trimmed
