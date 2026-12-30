"""Layers for the head set the user sent on 30 Dec (72 PNGs, 36 front + 36 side, 1024x1024).

One scale for every expression and both views: each PNG is cropped to the union box of the whole set
and written unchanged, so the layers are registered by construction. The pivot is the neck hole - the
centre of the head's flat bottom edge - and px_per_h makes the head 0.2976 H tall, the height the head
has in his turnaround.
"""
import json, os, glob
import numpy as np, cv2
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = '/downloads/yassin_face'
OUT = os.path.join(ROOT, 'characters', 'slim', 'head', 'yassin2')
HEAD_H = 0.2976          # the head's height in H, from his turnaround


def load(p):
    return np.asarray(Image.open(p).convert('RGBA')).astype(np.uint8)


def box(a):
    ys, xs = np.nonzero(a[..., 3] > 20)
    return xs.min(), ys.min(), xs.max(), ys.max()


def eyes_and_brow(a):
    """the eyes are the black blobs enclosed by the head; the brows are the brown ones above them"""
    rgb = a[..., :3].astype(int); al = a[..., 3] > 20
    dark = ((rgb.max(2) < 95) & al).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    edge = set(lab[0]) | set(lab[-1]) | set(lab[:, 0]) | set(lab[:, -1])
    blobs = [i for i in range(1, n) if i not in edge and 1500 < st[i, 4] < 9000
             and st[i, 2] < 120 and st[i, 3] < 160]
    eye_top = float(min(st[i, 1] for i in blobs)) if blobs else None
    brow = ((rgb[..., 0] > 85) & (rgb[..., 0] < 175) & (rgb[..., 1] > 30) & (rgb[..., 1] < 105)
            & (rgb[..., 2] < 75) & al).astype(np.uint8)
    m, lb, sb, _ = cv2.connectedComponentsWithStats(brow, 8)
    cand = [i for i in range(1, m) if sb[i, 4] > 300 and sb[i, 2] > 25 and sb[i, 3] < 40
            and (eye_top is None or sb[i, 1] < eye_top)]
    brow_top = float(min(sb[i, 1] for i in cand)) if cand else None
    return eye_top, brow_top


def skin_half(a, y):
    rgb = a[..., :3].astype(int); al = a[..., 3] > 20
    skin = ((rgb[..., 0] > 150) & (rgb[..., 1] > 60) & (rgb[..., 1] < 200) & (rgb[..., 2] < 115)
            & (rgb[..., 0] - rgb[..., 2] > 85) & al)
    r = np.nonzero(skin[int(y)])[0]
    return (r.max() - r.min() + 1) / 2.0 if len(r) else None


def build():
    os.makedirs(OUT, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(SRC, 'boy_*.png')))
    imgs = {os.path.basename(f): load(f) for f in fs}
    bx = [box(a) for a in imgs.values()]
    ux0, uy0 = min(b[0] for b in bx), min(b[1] for b in bx)
    ux1, uy1 = max(b[2] for b in bx), max(b[3] for b in bx)
    info = {'box': [int(ux0), int(uy0), int(ux1), int(uy1)], 'views': {}, 'expr': {}}
    hat_w = None
    for view in ('front', 'side'):
        ref = imgs['boy_%s_talk_neutral.png' % view]
        eye, brow = eyes_and_brow(ref)
        b = box(ref)
        h = b[3] - b[1] + 1
        px_per_h = h / HEAD_H
        # the neck hole: the centre of the flat bottom edge
        al = ref[..., 3] > 20
        rows = [y for y in range(b[3], b[1], -1) if (np.nonzero(al[y])[0].size > 1 and
                                                       np.ptp(np.nonzero(al[y])[0]) > 120)]
        yb = rows[0]
        run = np.nonzero(al[yb])[0]
        pivot = [(run.min() + run.max()) / 2.0, float(yb)]
        info['views'][view] = dict(
            pivot=pivot, px_per_h=float(px_per_h), head_box=[int(v) for v in b],
            eye=(pivot[1] - eye) / px_per_h, brow=(pivot[1] - brow) / px_per_h,
            top=(pivot[1] - b[1]) / px_per_h, half_w=(b[2] - b[0] + 1) / 2.0 / px_per_h,
            face_half=(skin_half(ref, b[1] + 0.90 * h) or (b[2] - b[0]) / 2.0) / px_per_h,
            over_hair=True, box0=[int(ux0), int(uy0)],
            hat_w=None, hat_cx=None)
        v = info['views'][view]
        al = ref[..., 3] > 20
        ybrow = int(round(pivot[1] - v['brow'] * px_per_h))
        run = np.nonzero(al[ybrow])[0]
        rgb = ref[..., :3].astype(int)
        skin = ((rgb[..., 0] > 150) & (rgb[..., 1] > 60) & (rgb[..., 1] < 200) & (rgb[..., 2] < 115)
                & (rgb[..., 0] - rgb[..., 2] > 85) & al)
        ys, xs = np.nonzero(skin)
        v['hat_cx'] = float(((xs.min() + xs.max()) / 2.0 - pivot[0]) / px_per_h)
        if view == 'front':
            hat_w = v['face_half'] * 1.05          # one hat, sized to the skull, used in both views
        v['hat_w'] = hat_w
    for name, a in imgs.items():
        stem = name[len('boy_'):-4]
        crop = a[uy0:uy1 + 1, ux0:ux1 + 1]
        Image.fromarray(crop).save(os.path.join(OUT, stem + '.png'))
        info['expr'].setdefault(stem.split('_', 1)[0], []).append(stem.split('_', 1)[1])
    json.dump(info, open(os.path.join(OUT, 'yassin2_head.json'), 'w'), indent=1)
    for v, i in info['views'].items():
        print(v, 'px_per_h %.0f' % i['px_per_h'], 'pivot', [round(x) for x in i['pivot']],
              'top %.4f eye %.4f brow %.4f half_w %.4f face_half %.4f'
              % (i['top'], i['eye'], i['brow'], i['half_w'], i['face_half']))
    print('wrote', len(imgs), 'layers to', OUT)
    return info


if __name__ == '__main__':
    build()
