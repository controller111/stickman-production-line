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


def split_pieces(img):
    """the front cut arrives as two separate pieces: the hair mass, and the long lock that in his
    painting leaves that mass and runs down past the chin. They are split so the lock can be drawn
    behind the head - which is where it belongs, and which is what makes it read as part of the
    hair rather than a brown shape stuck to the cheek - and the mass in front of the head."""
    a = np.array(img.convert('RGBA'))
    al = a[..., 3] > 40
    H, W = al.shape
    seen = np.zeros_like(al, bool)
    comps = []
    for y in range(H):
        for x in range(W):
            if al[y, x] and not seen[y, x]:
                stack = [(y, x)]
                seen[y, x] = True
                pts = []
                while stack:
                    cy, cx = stack.pop()
                    pts.append((cy, cx))
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < H and 0 <= nx < W and al[ny, nx] and not seen[ny, nx]:
                                seen[ny, nx] = True
                                stack.append((ny, nx))
                comps.append(pts)
    if len(comps) < 2:
        return img.convert('RGBA'), (0, 0), None, (0, 0)
    comps.sort(key=len, reverse=True)
    out = []
    org = []
    for pts in comps[:2]:
        m = np.zeros_like(al)
        for y, x in pts:
            m[y, x] = True
        piece = a.copy()
        piece[..., 3] = np.where(m, a[..., 3], 0)
        ys, xs = np.where(m)
        org.append((int(xs.min()), int(ys.min())))
        out.append(Image.fromarray(piece).crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)))
    return out[0], org[0], out[1], org[1]


def fit_parts(view, head_w, head_h, extra=1.0, face_box=None):
    """like fit(), but for the front view also returns the long lock as its own image and offset,
    in the same head pixels, so the caller can put it behind the head.

    The two pieces are cropped to their own ink when they are split, so each one's offset is the
    cut's offset plus its own origin inside the cut, scaled by the same factor."""
    hair, dx, dy, trimmed = fit(view, head_w, head_h, extra=extra)
    if view != 'front':
        return hair, dx, dy, None, 0.0, 0.0, trimmed
    name, scale, off, rim = HAIR[view]
    cut = Image.open(os.path.join(WIG, name)).convert('RGBA')
    mass, morg, lock, lorg = split_pieces(cut)
    k = scale * extra
    def place(piece):
        w, h = int(round(piece.width * k)), int(round(piece.height * k))
        return piece.resize((w, h), Image.LANCZOS)
    m2 = place(mass)
    mx = dx + morg[0] * k
    my = dy + morg[1] * k
    if face_box is not None:
        m2 = trim_hairline(m2, face_box, (mx, my))
    l2 = None
    lx = ly = 0.0
    if lock is not None:
        l2 = place(lock)
        lx = dx + lorg[0] * k
        ly = dy + lorg[1] * k
    return m2, mx, my, l2, lx, ly, trimmed


# his card cell 1's hairline, measured off the card: the depth of the hair's lower edge below the
# top of the face box, as a fraction of the face width, at the centre and at 15% either side of it.
# His fringe is parted in the middle - open at the centre, falling away over the temples - which is
# what frames his face; ours came down over the middle of the forehead instead.
HAIRLINE = [(0.0, 0.107), (0.15, 0.256), (0.5, 0.256)]


def hairline_depth(u):
    """the depth his hairline sits at, u being the distance from the face's centre as a fraction
    of the face width, negative to the left"""
    a = abs(u)
    if a <= HAIRLINE[0][0]:
        return HAIRLINE[0][1]
    for (u0, d0), (u1, d1) in zip(HAIRLINE, HAIRLINE[1:]):
        if a <= u1:
            t = (a - u0) / (u1 - u0)
            return d0 + (d1 - d0) * t
    return HAIRLINE[-1][1]


def trim_hairline(img, face_box, origin, feather=3):
    """trim the fringe's lower edge to his hairline curve, and nothing else.

    face_box is (x0, y0, w, h) and origin is where img's top-left sits, both in head pixels.
    Only columns inside the face are touched; outside them his painted silhouette is left alone."""
    a = np.array(img.convert('RGBA'))
    fx0, fy0, fw, fh = face_box
    ox, oy = origin
    cx = fx0 + fw / 2.0
    al = a[..., 3].astype(np.float32)
    H, W = al.shape
    for xi in range(W):
        head_x = ox + xi
        u = (head_x - cx) / fw
        if abs(u) > 0.5:
            continue
        ty = fy0 + hairline_depth(u) * fw
        yi = ty - oy
        lo = int(np.floor(yi))
        for y in range(max(0, lo), H):
            if y >= lo + feather:
                al[y, xi] = 0.0
            elif y >= lo:
                t = (y - lo + 1) / float(feather)
                al[y, xi] = al[y, xi] * (1.0 - t)
    a[..., 3] = np.clip(al, 0, 255).astype(np.uint8)
    return Image.fromarray(a)
