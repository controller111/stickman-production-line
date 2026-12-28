#!/usr/bin/env python3
"""The 3x3 head sheet: bare head / head+face / head+wig, front-side-back, with the measured
numbers under every image.

The head is the user's bare square head, cut from heads/square/head_3views-8f8a55d6.png (the
three-view sheet with no hair). Row 1 is that head with its own drawn features cleaned off, so
only the head shape is left. Row 2 puts our current expression-sheet face on it. Row 3 adds the
short wig the user sent (girl_short_wig_only.svg). Nothing here writes an engine file.
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qanaa_face as QF

ROOT = QF.ROOT
REPO = os.path.dirname(os.path.dirname(ROOT))
SHEET = os.path.join(REPO, 'heads', 'square', 'head_3views-8f8a55d6.png')
ZOOM = 1.9
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONTB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
BG = (247, 246, 242)
SKIN = (240, 160, 16)
INK = (26, 20, 16)
# measured on the sheet: face box per view, and the back head box (no face there, same size as front)
FACE = {'front': (262, 304, 426, 458), 'side': (1050, 285, 1156, 460), 'back': (1631, 304, 1795, 458)}


def load_sheet():
    a = cv2.imread(SHEET)[..., ::-1]
    return a


def skin_mask(a):
    r, g, b = [a[..., i].astype(int) for i in range(3)]
    return (r > 195) & (g > 100) & (g < 200) & (b < 100)


def crop(a, box, pad=3):
    x0, y0, x1, y1 = box
    return a[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]


def bare_face(a, box, view):
    """the head with its drawn features cleaned off: inpaint everything inside the face box that is
    not skin, plus the tongue, so only the head shape and its outline are left"""
    x0, y0, x1, y1 = box
    sub = a[y0:y1, x0:x1].copy()
    sk = skin_mask(sub)
    r, g, b = [sub[..., i].astype(int) for i in range(3)]
    pink = (r > 150) & (r < 230) & (g > 60) & (g < 150) & (b > 90) & (b < 190)
    core = sk.copy().astype(np.uint8)
    core = cv2.erode(core, np.ones((9, 9), np.uint8))          # keep the face outline
    m = ((core > 0) & (~sk)).astype(np.uint8) * 255
    m[pink] = 255
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    out = cv2.inpaint(sub, m, 7, cv2.INPAINT_TELEA)
    # the tongue can hang past the chin; whatever is left of it goes back to skin inside the face
    r, g, b = [out[..., i].astype(int) for i in range(3)]
    pink2 = ((r > 150) & (r < 235) & (g > 55) & (g < 160) & (b > 85) & (b < 200)) & sk
    out[pink2] = SKIN
    return out


def eye_target(box, view):
    """where our face's eye centre goes: the same rule build() uses, on the sheet's face box"""
    x0, y0, x1, y1 = box
    depth, height = x1 - x0, y1 - y0
    if view == 'side':
        eye = (x1 - QF.SIDE_EYE[0] * depth, y0 + QF.SIDE_EYE[1] * height)
        scale = QF.SIDE_EYE_H * height / 68.0
    else:
        scale = QF.FRONT_EYE_SPACING / 110.0
        eye = ((x0 + x1) / 2.0, QF.FRONT_EYE_Y - (304 - y0))
    return eye, scale


def add_face(img, box, view, crop_org):
    """our expression-sheet eye + closed mouth, placed in crop coordinates"""
    if view == 'back':
        return img
    G = QF.groups()
    eye, scale = eye_target(box, view)
    tgt = (eye[0] - crop_org[0], eye[1] - crop_org[1])
    cv = Image.fromarray(img)
    QF.paste_face(cv, G['%s-neutral' % view], scale, tgt, 'eye')
    QF.paste_face(cv, G['%s-neutral' % view], scale, tgt, 'mouth')
    return np.array(cv)


def add_wig(img, box, view, crop_org):
    """the short wig svg, placed the way qanaa_face.build() places it"""
    P = [p.copy() for p in QF.wig_paths()]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    rx0, ry0, rx1, ry1 = QF.FACE_REF[view] if view in QF.FACE_REF else QF.FACE_REF['front']
    if view == 'front':
        s = bw / float(rx1 - rx0); ox, oy = x0 - rx0 * s, y0 - ry0 * s
    elif view == 'side':
        s = float(os.environ.get('QF_SIDE_SCALE', '1.30'))
        ox = x1 - P[2][:, 0].max() * s
        oy = (y1 + 0.45 * bh) - P[2][:, 1].max() * s
    else:
        pts = P[1]
        s = bw / float(pts[:, 0].max() - pts[:, 0].min()) * 1.15
        ox = (x0 + x1) / 2.0 - (pts[:, 0].min() + pts[:, 0].max()) / 2.0 * s
        oy = y0 - pts[:, 1].min() * s - 0.10 * bh
    SS = 4
    W, H = img.shape[1], img.shape[0]
    cv = Image.fromarray(img).resize((W * SS, H * SS), Image.LANCZOS)
    d = ImageDraw.Draw(cv)
    for i in QF.WIG_PATHS[view]:
        q = [((px * s + ox - crop_org[0]) * SS, (py * s + oy - crop_org[1]) * SS) for px, py in P[i]]
        d.polygon(q, fill=QF.FILL)
        d.line(q + [q[0]], fill=QF.STROKE, width=max(1, int(round(3 * s * SS))), joint='curve')
    for i in QF.EAR.get(view, []):
        q = [((px * s + ox - crop_org[0]) * SS, (py * s + oy - crop_org[1]) * SS) for px, py in P[i]]
        d.polygon(q, fill=SKIN + (255,))
        d.line(q + [q[0]], fill=INK + (255,), width=max(1, int(round(2 * s * SS))), joint='curve')
    return np.array(cv.resize((W, H), Image.LANCZOS))


def to_rgba(img):
    a = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    return a


def numbers(box, org, img=None):
    x0, y0, x1, y1 = box
    ox_, oy_ = x0 - org[0], y0 - org[1]
    fw, fh = x1 - x0, y1 - y0
    L = ['head %d x %d px    w/h %.2f' % (fw, fh, fw / float(fh))]
    if img is not None:
        r, g, b = [img[..., i].astype(int) for i in range(3)]
        sk = (r > 195) & (g > 100) & (g < 200) & (b < 100)
        n, lab, st, cen = cv2.connectedComponentsWithStats(sk.astype(np.uint8), 8)
        ears = [st[i] for i in range(1, n) if st[i][4] > 120 and st[i][2] < 0.25 * fw]
        if ears:
            e = sorted(ears, key=lambda s: s[0])[0]
            L.append('ear   x %.2f  y %.2f    %d x %d (%.2f x %.2f)'
                     % ((e[0] + e[2] / 2 - ox_) / fw, (e[1] + e[3] / 2 - oy_) / fh, e[2], e[3], e[2] / fw, e[3] / fh))
        mx = img.max(2)
        dk = (mx < 100)
        n, lab, st, cen = cv2.connectedComponentsWithStats(dk.astype(np.uint8), 8)
        eyes = [st[i] for i in range(1, n) if 30 < st[i][4] < 400 and st[i][2] < 0.15 * fw and st[i][3] < 0.25 * fh
                and st[i][1] > oy_ + 0.25 * fh and st[i][1] < oy_ + 0.75 * fh]
        if eyes:
            eyes.sort(key=lambda s: s[0])
            e = eyes[0]
            L.append('eye   x %.2f  y %.2f    %d x %d (%.2f x %.2f)'
                     % ((e[0] + e[2] / 2 - ox_) / fw, (e[1] + e[3] / 2 - oy_) / fh, e[2], e[3], e[2] / fw, e[3] / fh))
            if len(eyes) > 1:
                L.append('eye gap %.2f of head width' % ((eyes[1][0] - eyes[0][0]) / fw))
    return L


def main():
    a = load_sheet()
    rows = [('Bare head   (no hair, no face)', 'bare'),
            ('Head + face   (our expression-sheet face)', 'face'),
            ('Head + wig   (girl_short_wig_only.svg + face)', 'wig')]
    imgs, nums = {}, {}
    for v in ('front', 'side', 'back'):
        box = FACE[v]
        org = (box[0] - 3, box[1] - 3)
        base = bare_face(a, box, v) if v != 'back' else None
        if base is None:                                    # back: no face on the sheet, keep the box
            base = a[box[1]:box[3], box[0]:box[2]].copy()
            r, g, b = [base[..., i].astype(int) for i in range(3)]
            base[(r > 195) & (g > 100) & (b < 100)] = SKIN
        bare = np.dstack([base, np.full(base.shape[:2], 255, np.uint8)])
        face = add_face(base, box, v, org)
        wig = add_wig(face, box, v, org)
        imgs[('bare', v)] = bare
        imgs[('face', v)] = to_rgba(face)
        imgs[('wig', v)] = to_rgba(wig)
        nums[('bare', v)] = numbers(box, org, bare[..., :3])
        nums[('face', v)] = numbers(box, org, face)
        nums[('wig', v)] = numbers(box, org, face)
        print('==', v); print('\n'.join(nums[('face', v)]))
    cw = int(max(im.shape[1] for im in imgs.values()) * ZOOM) + 40
    chh = int(max(im.shape[0] for im in imgs.values()) * ZOOM) + 40
    nlines = max(len(n) for n in nums.values())
    ft = ImageFont.truetype(FONT, 16); fb = ImageFont.truetype(FONTB, 22)
    lab_h = nlines * 19 + 14
    W = cw * 3 + 30; H = (chh + lab_h + 40) * 3 + 30
    sheet = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(sheet)
    for r, (name, key) in enumerate(rows):
        y = 22 + r * (chh + lab_h + 40)
        d.text((24, y), name, fill=(25, 25, 25), font=fb)
        for c, v in enumerate(('front', 'side', 'back')):
            im = imgs[(key, v)]
            pim = Image.fromarray(im).resize((int(im.shape[1] * ZOOM), int(im.shape[0] * ZOOM)), Image.LANCZOS)
            x = 15 + c * cw + (cw - pim.width) // 2
            yy = y + 32
            d.rectangle([x - 6, yy - 6, x + pim.width + 6, yy + pim.height + 6], outline=(214, 212, 205))
            sheet.paste(pim, (x, yy), pim)
            d.text((15 + c * cw + 10, yy - 28), v.upper(), fill=(95, 95, 95), font=ft)
            for i, line in enumerate(nums[(key, v)]):
                d.text((15 + c * cw + 8, yy + pim.height + 14 + i * 19), line, fill=(40, 40, 40), font=ft)
    out = '/downloads/head_grid_3x3.png'
    sheet.save(out)
    print('wrote', out, sheet.size)


if __name__ == '__main__':
    main()
