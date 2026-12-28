#!/usr/bin/env python3
"""The girl's wig, rebuilt to his 10:29 reference: three views, compared beside his sheet.

Front and side stay his vector paths (scaled to his proportions, the side tail cut to his hang).
All three views are his own vector paths. His back path does carry the small ponytail:
the back hair is one flat shape on white, so it is segmented out of his drawing and used as-is,
shading and parting included, nothing invented.

Also writes characters/slim/head_girl/{view}_head.png at the engine's face width so the rig wears
the corrected wig, and out/qanaa/wig_compare.png: his view beside ours, same head size.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
import qanaa_heads as Q

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'out', 'qanaa')
REF = '/downloads/1000275983-398e1808-890528c0.jpg'
DST = os.path.join(ROOT, 'characters', 'slim', 'head_girl')
THIRDS = {'front': (0, 683), 'side': (683, 1366), 'back': (1366, 2048)}
HIS_FACE_BACK = (1606, 190, 1850, 523)
EAR_K = 0.72          # his ears are small tabs; our ear layer is drawn bigger
TAIL_K = 0.75         # side tail hang below the chin, in face-heights, as his sheet has it
REF_FACE_W = 276.0


def raster_back_layer():
    """his back hair, segmented out of his own reference sheet"""
    ref = Image.open(REF).convert('RGB')
    x0, x1 = THIRDS['back']
    crop = ref.crop((x0, 0, x1, ref.height))
    a = np.asarray(crop).astype(int)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    hair = (R > 20) & (R < 150) & (G > 5) & (G < 105) & (B < 90) & (R - B > 15) & (R - G > 8)
    ys, xs = np.nonzero(hair)
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    m = np.zeros(a.shape[:2], np.uint8)
    m[hair] = 255
    # his ear tabs sit on the hair; their dark outline comes through as thin strokes round the mass,
    # so only the largest blob of hair is kept
    import cv2
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        big = 1 + int(np.argmax(st[1:, 4]))
        m = np.where(lab == big, 255, 0).astype(np.uint8)
    # one pixel out to keep his outline, one back in to drop the white fringe the jpeg leaves
    from PIL import ImageFilter
    mm = Image.fromarray(m).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    rgb = np.asarray(crop).copy()
    near_white = (rgb[..., 0] > 232) & (rgb[..., 1] > 232) & (rgb[..., 2] > 232)
    al = np.asarray(mm).copy()
    al[near_white] = 0
    rgba = np.dstack([rgb, al])
    return Image.fromarray(rgba[by0:by1, bx0:bx1], 'RGBA')


def ear_layer(view, hair=None):
    """his ear tabs, solid, at the size and place Main approved (0.72).

    The tabs used to be cut straight out of the head sheet, whose background is grey and whose
    tab is drawn as an outline with a thin fill. At 0.72 that came out as a hollow rectangle with
    a grey edge, which is the grey rectangle and the grey seam at the ear line. Same box, same
    0.72, but drawn solid in his skin and his line instead of cropped.
    """
    from PIL import ImageDraw
    W, H, HX, HY, hw, hh = Q.canvas(view)
    out = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    boxes = list(Q.EARS[view])
    if not boxes or view in ('side', 'back'):
        # his side view has no tab; in his own back-view drawings (plate 19) the hair covers the ears,
        # and a thin tab on top of the back mass read as an orange stick floating at the hair edge
        return out
    base = np.asarray(Q.base_layer(view).convert('RGBA'))
    cx, cy = int(HX + hw / 2), int(HY + hh / 2)
    fill = tuple(int(v) for v in base[cy, cx][:3]) + (255,)
    ink = (28, 18, 12, 255)
    d = ImageDraw.Draw(out)
    tw, th = boxes[0][2] * EAR_K, boxes[0][3] * EAR_K
    if view == 'back' and hair is not None:
        # the back is hair all over: his tabs stand outside the hair mass, not on the face edge
        hb = hair.getbbox()
        y0 = hb[1] + 0.42 * (hb[3] - hb[1])
        # the edge at the tab's own height, not the widest point of the whole mass, so it stays attached
        band = np.asarray(hair)[int(y0):int(y0 + th), :, 3] > 40
        cols = np.nonzero(band.any(0))[0]
        xl, xr = int(cols.min()), int(cols.max()) + 1
        for side in (-1, 1):
            x0 = xl - tw + 5 if side < 0 else xr - 5
            d.rectangle([x0, y0, x0 + tw, y0 + th], fill=fill, outline=ink,
                        width=max(2, int(round(0.012 * hw))))
        return out
    y0 = HY + 0.30 * hh
    # his tabs stand proud of the face edge, not inside it, so the outer edge is what is anchored.
    # The side view shows one ear, at the back of the head.
    sides = () if view == 'side' else (-1, 1)
    for side in sides:
        x0 = HX - tw if side < 0 else HX + hw
        d.rectangle([x0, y0, x0 + tw, y0 + th], fill=fill, outline=ink,
                    width=max(2, int(round(0.012 * hw))))
    return out


def mask_to_hair(base, hair):
    """his back view is hair all over: no square corner of the skin block may show round it"""
    b = np.array(base.convert('RGBA'))
    ha = np.asarray(hair.convert('RGBA'))[..., 3]
    keep = (ha > 10).astype(np.uint8)
    keep = np.asarray(Image.fromarray(keep * 255).filter(__import__('PIL.ImageFilter', fromlist=['x']).MaxFilter(3))) > 10
    b[..., 3] = np.where(keep, b[..., 3], 0)
    return Image.fromarray(b, 'RGBA')


def head(view):
    """his vector wig on all three views: same paths, same fit, only the hang cut on the side"""
    hair = Q.hair_cut_layer(view)
    if view == 'side':
        hair = clip_tail(view, hair)
    if view == 'back':
        # his back view is hair all over, so the skin block only ever showed its corners
        return Q.compose([hair, ear_layer(view, hair)])
    layers = [Q.base_layer(view), hair, ear_layer(view),
              Q.eyes_layer('girl', view), Q.mouth_layer('neutral', view)]
    return Q.compose(layers)


def clip_tail(view, layer):
    """cut the side tail's hang to his 0.75 face-heights below the chin"""
    fb = Q._face_box(Q.base_layer(view))
    limit = fb['y1'] + TAIL_K * fb['h']
    a = np.array(layer)
    yy = np.arange(a.shape[0])[:, None] * np.ones((1, a.shape[1]))
    a[yy > limit, 3] = 0
    return Image.fromarray(a, 'RGBA')


def back_layer_placed(view):
    W, H, HX, HY, hw, hh = Q.canvas(view)
    lay = raster_back_layer()
    target_w = 1.07 * hw
    k = target_w / float(lay.width)
    lay = lay.resize((int(round(lay.width * k)), int(round(lay.height * k))), Image.LANCZOS)
    out = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    ox = int(round(HX + hw / 2.0 - lay.width / 2.0))
    oy = int(round(HY + 1.02 * hh - lay.height))
    out.alpha_composite(lay, (ox, oy))
    return out


def measure(im):
    a = np.asarray(im.convert('RGB')).astype(int)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    skin = (R > 170) & (G > 110) & (G < 190) & (B < 110) & (R - B > 90)
    hair = (R > 20) & (R < 150) & (G > 5) & (G < 105) & (B < 90) & (R - B > 15) & (R - G > 8)
    o = {}
    for k, m in (('skin', skin), ('hair', hair)):
        if not m.any():
            return None
        ys, xs = np.nonzero(m)
        o[k] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    sk, ha = o['skin'], o['hair']
    fw, fh = float(sk[2] - sk[0]), float(sk[3] - sk[1])
    return (ha[2] - ha[0]) / fw, (sk[1] - ha[1]) / fh, (ha[3] - sk[3]) / fh


def align_to_original(im, view):
    """the engine crops a fixed face-sized window from the head PNG, so the head has to sit where
    the preset's head sat: same canvas, content scaled to the old content width and put at its top-left"""
    # the preset as the engine had it before this rebuild. Kept in the repo, not /tmp: a wiped
    # temp dir used to make this silently return the image unchanged, which renders the head
    # zoomed and clipped against the engine's fixed face window.
    orig = os.path.join(os.path.dirname(os.path.dirname(ROOT)), 'heads', 'square', 'girl', '_preset_%s.png' % view)
    if not os.path.exists(orig):
        orig = '/tmp/orig_%s.png' % view
    o = Image.open(orig).convert('RGBA')
    if o.size != im.size:
        return im
    def bbox(x):
        a = np.asarray(x)
        ys, xs = np.nonzero(a[..., 3] > 20)
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    ob, nb = bbox(o), bbox(im)
    k = (ob[2] - ob[0]) / float(max(1, nb[2] - nb[0]))
    sm = im.resize((max(1, int(round(im.width * k))), max(1, int(round(im.height * k)))), Image.LANCZOS)
    sb = bbox(sm)
    out = Image.new('RGBA', im.size, (0, 0, 0, 0))
    out.alpha_composite(sm, (ob[0] - sb[0], ob[1] - sb[1]))
    return out


def head_crop(im):
    a = np.asarray(im.convert('RGBA'))
    ys, xs = np.nonzero(a[..., 3] > 20)
    pad = 6
    return im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad),
                    min(im.width, xs.max() + pad), min(im.height, ys.max() + pad)))


def main():
    ref = Image.open(REF).convert('RGB')
    rows = []
    for view in ('front', 'side', 'back'):
        o = head_crop(head(view).convert('RGBA'))
        x0, x1 = THIRDS[view]
        his_all = ref.crop((x0, 0, x1, ref.height))
        a = np.asarray(his_all).astype(int)
        R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
        skin = (R > 170) & (G > 110) & (G < 190) & (B < 110) & (R - B > 90)
        hair = (R > 20) & (R < 150) & (G > 5) & (G < 105) & (B < 90) & (R - B > 15) & (R - G > 8)
        m = skin | hair
        ys, xs = np.nonzero(m)
        # the head is the top block of skin+hair: cut at the neck (first wide row gap)
        rows_mask = m.sum(axis=1)
        top = ys.min()
        cut = top
        for y in range(top, m.shape[0]):
            if rows_mask[y] < 6 and y > top + 40:
                cut = y
                break
        his = his_all.crop((max(0, xs.min() - 6), max(0, top - 6), min(his_all.width, xs.max() + 6), cut + 6))
        k = o.height / float(his.height)
        his = his.resize((int(his.width * k), o.height), Image.LANCZOS)
        HEAD = 46
        row = Image.new('RGB', (his.width + o.width + 60, o.height + HEAD + 12), (255, 255, 255))
        row.paste(his, (0, HEAD))
        row.paste(o, (his.width + 60, HEAD), o)
        d = ImageDraw.Draw(row)
        hm, om = measure(his), measure(o)
        d.text((10, 6), '%s  HIS: hair/face %.2f above %.2f below %.2f' % ((view,) + hm), fill=(0, 0, 0))
        if om is None:
            d.text((his.width + 70, 6), 'OURS: no face in this view', fill=(0, 0, 0))
        else:
            d.text((his.width + 70, 6), 'OURS: %.2f above %.2f below %.2f' % om, fill=(0, 0, 0))
        d.line([(0, HEAD - 4), (row.width, HEAD - 4)], fill=(190, 190, 190))
        d.text((10, HEAD + 4), 'his', fill=(150, 0, 0))
        d.text((his.width + 70, HEAD + 4), 'ours', fill=(0, 80, 150))
        rows.append(row)
        os.makedirs(DST, exist_ok=True)
        hx0, hy0, hx1, hy1 = Q.HEAD[view]
        f = REF_FACE_W / float(hx1 - hx0)
        # the back has no face: its whole content is hair, so aligning content width to the old
        # preset (whose back hair was 1.34 face-widths across) would scale the corrected 1.07
        # straight back up. The canvas is already the preset's frame, so it goes out as drawn.
        full = head(view).convert('RGBA')
        if view != 'back':
            full = align_to_original(full, view)
        preset = os.path.join(os.path.dirname(os.path.dirname(ROOT)), 'heads', 'square', 'girl')
        os.makedirs(preset, exist_ok=True)
        full.save(os.path.join(preset, view + '.png'))
        g = full.resize((max(1, int(round(full.width * f))), max(1, int(round(full.height * f)))), Image.LANCZOS)
        g.save(os.path.join(DST, view + '_head.png'))
    W = max(r.width for r in rows)
    H = sum(r.height for r in rows) + 30
    sheet = Image.new('RGB', (W, H), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height + 10
    sheet.save(os.path.join(OUT, 'wig_compare.png'))
    print('wrote', os.path.join(OUT, 'wig_compare.png'), sheet.size)


if __name__ == '__main__':
    main()
