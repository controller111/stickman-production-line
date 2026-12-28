#!/usr/bin/env python3
"""The girl's wig, rebuilt to his 10:29 reference: three views, compared beside his sheet.

Front and side stay his vector paths (scaled to his proportions, the side tail cut to his hang).
The back view is cut from his own raster reference, because his vector back path has no ponytail:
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
TAIL_K = 0.80         # side tail hang: ours 0.94 face-heights, his 0.75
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


def ear_layer(view):
    """our ear layer, scaled to his small tabs about the head centre"""
    e = Q.ears_layer(view).convert('RGBA')
    W, H, HX, HY, hw, hh = Q.canvas(view)
    cx, cy = HX + hw / 2.0, HY + hh / 2.0
    out = Image.new('RGBA', e.size, (0, 0, 0, 0))
    sm = e.resize((max(1, int(e.width * EAR_K)), max(1, int(e.height * EAR_K))), Image.LANCZOS)
    ox = int(round(cx - (cx - 0) * EAR_K))
    oy = int(round(cy - (cy - 0) * EAR_K))
    out.alpha_composite(sm, (ox, oy))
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
    base = Q.base_layer(view)
    if view == 'back':
        # his back view is hair all over: the skin block behind it only ever showed its corners
        # and its outline as an orange rim round the hair, so it is left out and the ears go on top
        hair = back_layer_placed(view)
        return Q.compose([hair, ear_layer(view)])
    else:
        hair = Q.hair_cut_layer(view)
        if view == 'side':
            hair = clip_tail(view, hair)
    layers = [base, hair, ear_layer(view)]
    if view != 'back':
        layers += [Q.eyes_layer('girl', view), Q.mouth_layer('neutral', view)]
    return Q.compose(layers)


def clip_tail(view, layer):
    """cut the side tail's hang to his 0.75 face-heights below the chin"""
    fb = Q._face_box(Q.base_layer(view))
    limit = fb['y1'] + TAIL_K * fb['h'] * (0.75 / 0.94)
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
    o = Image.open('/tmp/orig_%s.png' % view).convert('RGBA')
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
        d.text((his.width + 70, 6), 'OURS: %.2f above %.2f below %.2f' % om, fill=(0, 0, 0))
        d.line([(0, HEAD - 4), (row.width, HEAD - 4)], fill=(190, 190, 190))
        d.text((10, HEAD + 4), 'his', fill=(150, 0, 0))
        d.text((his.width + 70, HEAD + 4), 'ours', fill=(0, 80, 150))
        rows.append(row)
        os.makedirs(DST, exist_ok=True)
        hx0, hy0, hx1, hy1 = Q.HEAD[view]
        f = REF_FACE_W / float(hx1 - hx0)
        full = align_to_original(head(view).convert('RGBA'), view)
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
