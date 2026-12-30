"""Swap the sheet's head onto the girl as she is drawn in a plate.

The body, the hands, the teddy, the shadow and the floor all stay exactly as he
drew them; only her head is replaced.  Her own head and hair are erased back to
the clean background plate, then the mounted head from the sheet is pasted on,
sized to the face that was there.

    python3 girl_headswap.py --plate 04 --cell 5,1 --mouth closed --out proof

Nothing here knows what her hair looks like: the hair is whatever ink comes
attached to the face on the sheet, so a new sheet is a drop-in.
"""
import argparse, os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import girl_mount as GM

PLATES = '/workspace/stickman-production-line/films/qanaa/plates'


def load_plate(plate):
    ref = Image.open(os.path.join(PLATES, 'reference', '%s.webp' % plate)).convert('RGB')
    cln = Image.open(os.path.join(PLATES, 'background_no_girl', '%s.webp' % plate)).convert('RGB')
    if cln.size != ref.size:
        cln = cln.resize(ref.size, Image.LANCZOS)
    return np.asarray(ref).astype(np.int16), np.asarray(cln).astype(np.int16)


def girl_masks(ref, cln):
    """Split the drawn girl into skin and hair, from the difference to her own clean plate."""
    d = np.abs(ref - cln).sum(2)
    girl = d > 40
    R, G, B = ref[..., 0], ref[..., 1], ref[..., 2]
    skin = girl & (R > 150) & (G > 70) & (G < 190) & (B < 110) & (R - B > 90)
    hair = girl & (R < 140) & (G < 105) & (B < 95) & (R >= G) & (G >= B - 6)
    return girl, skin, hair


def biggest(mask):
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n < 2:
        return None, mask
    i = 1 + int(np.argmax(st[1:, 4]))
    return st[i], (lab == i)


def face_of_plate(ref, cln):
    girl, skin, hair = girl_masks(ref, cln)
    st, m = biggest(skin)
    x, y, w, h, area = st
    # the chin is the last row at least half the widest row's width, as on the sheet
    rows = [int((m[r]).sum()) for r in range(y, y + h)]
    widest = max(rows)
    chin = y + max(i for i, v in enumerate(rows) if v >= 0.5 * widest)
    return dict(box=(int(x), int(y), int(x + w), int(y + h)), chin=int(chin),
                cx=int(x + w / 2), w=int(w), h=int(h), skin=m, hair=hair)


def sheet_head(row, col):
    art, off, k = GM.mount(row, col)
    a = art[..., 3]
    R, G, B = art[..., 0].astype(int), art[..., 1].astype(int), art[..., 2].astype(int)
    skin = (R > 150) & (G > 70) & (G < 190) & (B < 110) & (R - B > 90) & (a > 128)
    st, m = biggest(skin)
    x, y, w, h, area = st
    rows = [int(m[r].sum()) for r in range(y, y + h)]
    widest = max(rows)
    chin = y + max(i for i, v in enumerate(rows) if v >= 0.5 * widest)
    return art, dict(box=(x, y, x + w, y + h), chin=chin, cx=x + w / 2, w=w, h=h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', required=True)
    ap.add_argument('--cell', default='5,1')
    ap.add_argument('--fit', default='height', choices=['height', 'width'])
    ap.add_argument('--no-erase-hair', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    row, col = [int(v) for v in a.cell.split(',')]

    ref, cln = load_plate(a.plate)
    pf = face_of_plate(ref, cln)
    print('plate face', pf['box'], 'chin', pf['chin'], 'w', pf['w'], 'h', pf['h'])

    art, sf = sheet_head(row, col)
    print('sheet face', sf['box'], 'chin', sf['chin'], 'w', sf['w'], 'h', sf['h'])

    k = (pf['h'] / sf['h']) if a.fit == 'height' else (pf['w'] / sf['w'])
    print('scale %.4f by %s' % (k, a.fit))

    base = ref.copy()
    erase = pf['skin'] | (pf['hair'] if not a.no_erase_hair else False)
    base[erase] = cln[erase]

    # paste the head: chin on the plate's chin, face centre on the plate's centre
    hh, ww = art.shape[:2]
    nw, nh = max(1, int(round(ww * k))), max(1, int(round(hh * k)))
    head = np.asarray(Image.fromarray(art).resize((nw, nh), Image.LANCZOS))
    ax = int(round(pf['cx'] - sf['cx'] * k))
    ay = int(round(pf['chin'] - sf['chin'] * k))
    alpha = head[..., 3:4].astype(np.float32) / 255.0
    rgb = head[..., :3].astype(np.float32)

    H, W = base.shape[:2]
    x0, y0 = max(0, ax), max(0, ay)
    x1, y1 = min(W, ax + nw), min(H, ay + nh)
    sx0, sy0 = x0 - ax, y0 - ay
    patch = rgb[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    pa = alpha[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    dst = base[y0:y1, x0:x1].astype(np.float32)
    base[y0:y1, x0:x1] = (patch * pa + dst * (1 - pa)).astype(np.int16)

    out = Image.fromarray(base.astype(np.uint8))
    name = a.out or ('headswap_%s_%d_%d' % (a.plate, row, col))
    path = '/downloads/%s.png' % name
    out.save(path)
    print('wrote', path)


if __name__ == '__main__':
    main()
