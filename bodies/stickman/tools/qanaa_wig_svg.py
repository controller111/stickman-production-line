#!/usr/bin/env python3
"""His ponytail wig, taken from his own vector file instead of the raster sheet.

The file is four straight-line paths on one 2048x1152 canvas: the lock past her cheek, the side
view, the back view, the front fringe. They are parsed and rasterised here (no renderer needed),
kept as his fill #3B2314 and his stroke #1A0F08 at his width 3, and written as one RGBA layer per
view into films/qanaa/assets/wig_svg/{front,side,back}.png at 4x, so the layer is sharp at any
head size. His front path is only the fringe, so the side hair that frames her face in his raster
sheet is cut the same way and merged into the front layer; nothing is drawn from invention.
"""
import os, re, json
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, 'films', 'qanaa', 'assets')
SVG = os.path.join(ASSETS, 'girl_ponytail_wig.svg')
OUT = os.path.join(ASSETS, 'wig_svg')
SUP = 4
MERGE_RASTER = False   # his front path matches his raster front; nothing is missing (see notes)
FILL = (0x3B, 0x23, 0x14)
INK = (0x1A, 0x0F, 0x08)
LW = 3.0
VIEWS = {'front': (3, 0), 'side': (1,), 'back': (2,)}     # path indices per view


def paths(text):
    ds = re.findall(r'<path[^>]*d="([^"]+)"', text)
    out = []
    for d in ds:
        nums = re.findall(r'-?\d+(?:\.\d+)?', d)
        pts = [(float(nums[i]), float(nums[i + 1])) for i in range(0, len(nums) - 1, 2)]
        out.append(np.array(pts, float))
    return out


def render(polys, box):
    x0, y0, x1, y1 = box
    w, h = int(round((x1 - x0) * SUP)) + 1, int(round((y1 - y0) * SUP)) + 1
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    T = lambda P: [((p[0] - x0) * SUP, (p[1] - y0) * SUP) for p in P]
    for P in polys:
        Q = T(P)
        d.polygon(Q, fill=FILL + (255,), outline=INK + (255,))
        d.line(Q + [Q[0]], fill=INK + (255,), width=max(2, int(round(LW * SUP))), joint='curve')
    return im


RASTER_SHEET = 'girl_turnaround_ponytail.jpg'      # his 1280x720 sheet, exactly 1/1.6 of the vector
RASTER_UNIT = 1.6


def merge_front_side_hair(im, box, meta_front):
    """his front path is the fringe only. The side hair that frames her face exists only in his
    raster sheet, so it is segmented there, mapped onto the vector canvas (his sheet is exactly
    1/1.6 of the vector), and added where the vector has no hair. Nothing is drawn by hand."""
    import cv2
    sheet = cv2.imread(os.path.join(ASSETS, RASTER_SHEET))[..., ::-1].copy()
    hsv = cv2.cvtColor(sheet[:, :, ::-1].copy(), cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    hair = ((V >= 30) & (V <= 150) & (S >= 110) & (H >= 5) & (H <= 25)).astype(np.uint8)
    front_only = np.zeros_like(hair)
    front_only[:, :600] = hair[:, :600]          # his front view sits in the left third
    n, lab, st, _ = cv2.connectedComponentsWithStats(front_only, 8)
    keep = np.zeros_like(front_only)
    for i in range(1, n):
        if st[i, 4] >= 300:
            keep[lab == i] = 1
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = Image.fromarray((keep * 255).astype(np.uint8))
    f = RASTER_UNIT * SUP
    m = m.resize((int(round(m.width * f)), int(round(m.height * f))), Image.LANCZOS)
    canvas = Image.new('L', im.size, 0)
    canvas.paste(m, (int(round(-box[0] * SUP)), int(round(-box[1] * SUP))))
    a_ras = np.array(canvas) > 128
    a_svg = np.array(im)[..., 3] > 0
    grown = cv2.dilate(a_svg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    extra = a_ras & ~grown
    if not extra.any():
        meta_front['merged_side_hair'] = {'added_px': 0}
        return im
    # his ink line around the added hair, then his brown inside it
    lw = max(2, int(round(LW * SUP)))
    ring = cv2.dilate(extra.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * lw + 1,) * 2)) > 0
    lay = np.zeros((im.size[1], im.size[0], 4), np.uint8)
    lay[ring] = INK + (255,)
    lay[extra] = FILL + (255,)
    out = Image.new('RGBA', im.size, (0, 0, 0, 0))
    out.alpha_composite(Image.fromarray(lay))
    out.alpha_composite(im)
    meta_front['merged_side_hair'] = {'added_px': int(extra.sum()), 'upscale': round(f, 2),
                                     'source': RASTER_SHEET,
                                     'note': 'side hair from the raster sheet, upscaled %.1fx' % f}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    P = paths(open(SVG).read())
    print('paths', [tuple(np.round(p.min(axis=0)).astype(int)) + tuple(np.round(p.max(axis=0)).astype(int)) for p in P])
    meta = {}
    for view, idx in VIEWS.items():
        polys = [P[i] for i in idx]
        allp = np.vstack(polys)
        pad = LW * 2 + 2
        box = (allp[:, 0].min() - pad, allp[:, 1].min() - pad, allp[:, 0].max() + pad, allp[:, 1].max() + pad)
        im = render(polys, box)
        meta[view] = {'box': [round(float(v), 2) for v in box], 'w': im.width, 'h': im.height, 'sup': SUP}
        if view == 'front' and MERGE_RASTER:
            im = merge_front_side_hair(im, box, meta[view])
        im.save(os.path.join(OUT, view + '.png'))
        print(view, box, im.size)
    json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
