"""Head layers for the slim body, cut from ref/turnaround.png at ONE scale, so the face, the hair and
the mouth states are registered by construction.

The old layers in characters/slim/head/ were cut from different boxes at different scales
(front_head.png is a 2x cut of the face alone, front_hair.png is a 1x cut of the hair alone), which is
why the hair never composited and the head sat off its neck. This module rebuilds them.

Layers written per view (BGR, RGBA):
  <name>_head.png          the head as drawn, hair included - what a bare head wears
  <name>_face.png          the same head with the hair area filled with skin - what a hat covers
  <name>_mouth_<state>.png open / half / closed, same box, transparent except the mouth
and <name>_head.json: the chin pivot in layer px, the layer px per H, and the head's top and chin in H.
"""
import json, os
import numpy as np, cv2
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHEET = os.path.join(ROOT, 'ref', 'turnaround.png')
OUT = os.path.join(ROOT, 'characters', 'slim', 'head')
SLICES = {'front': (0, 380), 'side': (380, 760), 'back': (760, 1152)}
SCALE = 2.0
PX_PER_H_SHEET = 1166.0          # spec.json: sole y=1228, H=1166 px on this sheet


def _masks(sl):
    orange = ((sl[..., 0] > 190) & (sl[..., 1] > 100) & (sl[..., 1] < 200) & (sl[..., 2] < 95)).astype(np.uint8)
    dark = (sl.max(2) < 75).astype(np.uint8)
    pink = ((sl[..., 0] > 130) & (sl[..., 2] > 70) & (sl[..., 0] - sl[..., 1] > 35)).astype(np.uint8)
    return orange, dark, pink


def measure(view):
    """-> the head box in sheet px (hair included) and the chin point"""
    x0, x1 = SLICES[view]
    sheet = np.asarray(Image.open(SHEET).convert('RGB')).astype(int)[:, x0:x1]
    orange, dark, _ = _masks(sheet)
    ys, xs = np.nonzero(orange)
    if len(ys):
        face = (xs.min(), ys.min(), xs.max(), ys.max())
        chin = (float(xs.mean()) if False else (xs.min() + xs.max()) / 2.0, float(ys.max()))
        hd = dark.copy(); hd[ys.max() + 1:, :] = 0
        ys2, xs2 = np.nonzero(hd)
        hair = (xs2.min(), ys2.min(), xs2.max(), ys2.max())
    else:                                            # the back view is all hair
        ys2, xs2 = np.nonzero(dark)
        hair = (xs2.min(), ys2.min(), xs2.max(), ys2.max())
        face = hair; chin = ((hair[0] + hair[2]) / 2.0, float(hair[3]))
    box = (min(face[0], hair[0]) - 2, min(face[1], hair[1]) - 2,
           max(face[2], hair[2]) + 2, max(face[3], hair[3]) + 2)
    return sheet, box, chin, face


def cut(view, name='yassin'):
    sheet, box, chin, face = measure(view)
    x0, y0, x1, y1 = box
    crop = sheet[y0:y1, x0:x1].astype(np.uint8)
    h, w = crop.shape[:2]
    big = cv2.resize(crop, (int(round(w * SCALE)), int(round(h * SCALE))), interpolation=cv2.INTER_CUBIC)

    # background: near-white reached from the border
    light = (big.min(2) > 225).astype(np.uint8)
    n, lab = cv2.connectedComponents(light, connectivity=4)
    edge = set(lab[0]) | set(lab[-1]) | set(lab[:, 0]) | set(lab[:, -1])
    bg = np.isin(lab, list(edge - {0})) & (light > 0)
    alpha = np.where(bg, 0, 255).astype(np.uint8)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    orange, dark, pink = _masks(big)
    lum = big.astype(int).sum(2)
    skin_lum = float(np.median(lum[orange > 0])) if orange.any() else 400.0
    darkish = ((lum < 0.55 * skin_lum) & (alpha > 0)).astype(np.uint8)
    darkish = cv2.morphologyEx(darkish, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # the hair is the dark mass that reaches the top of the head; the eyes and the mouth are dark
    # too but they are separate blobs, and filling them with skin would wipe the face
    n, lab, st, _ = cv2.connectedComponentsWithStats(darkish)
    hair = np.zeros_like(darkish)
    if n > 1:
        tops = [st[i, 1] for i in range(1, n)]
        keep = 1 + int(np.argmin(tops))
        hair = (lab == keep).astype(np.uint8)
    hair = cv2.dilate(hair, np.ones((11, 11), np.uint8))            # the soft edge and the fringe outline

    head = np.dstack([big[..., ::-1], alpha])                     # BGR + alpha, hair included
    skin = np.median(big[orange > 0], 0).astype(np.uint8) if orange.any() else np.array([60, 160, 255], np.uint8)
    filled = big.copy(); filled[hair > 0] = skin                  # under a hat: no hair poking out
    face_layer = np.dstack([filled[..., ::-1], alpha])

    # the mouth: inside the face block, in its lower half, the tongue is the only pink there
    mouth_box = None
    fy0 = int(round((face[1] - y0) * SCALE)); fy1 = int(round((face[3] - y0) * SCALE))
    fx0 = int(round((face[0] - x0) * SCALE)); fx1 = int(round((face[2] - x0) * SCALE))
    if orange.any():
        reg = np.zeros((big.shape[0], big.shape[1]), np.uint8)
        mw = fx1 - fx0
        reg[fy0 + int(0.55 * (fy1 - fy0)):fy1, fx0 + int(0.28 * mw):fx0 + int(0.72 * mw)] = 1
        b = big.astype(int)
        seed = ((b[..., 2] * 100 > b[..., 0] * 58) & (b[..., 0] > 120) & (b[..., 0] < 215)
                & (b[..., 1] < 148) & (b[..., 2] > 85) & (reg > 0)).astype(np.uint8)
        if seed.sum() > 30:
            mm = cv2.dilate(seed, np.ones((13, 13), np.uint8)) & (alpha > 0) & (reg > 0)
            mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            ys, xs = np.nonzero(mm)
            my0, my1, mx0, mx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            patch = np.dstack([big, (mm * 255).astype(np.uint8)])[my0:my1, mx0:mx1]
            for state, k in (('open', 1.0), ('half', 0.55), ('closed', 0.14)):
                r = patch if k == 1.0 else cv2.resize(
                    patch, (patch.shape[1], max(2, int(round(patch.shape[0] * k)))), interpolation=cv2.INTER_AREA)
                lay = np.zeros((big.shape[0], big.shape[1], 4), np.uint8)
                top = my0 + (patch.shape[0] - r.shape[0]) // 2
                lay[top:top + r.shape[0], mx0:mx1] = r
                Image.fromarray(lay).save(os.path.join(OUT, '%s_%s_mouth_%s.png' % (name, view, state)))
            mouth_box = [mx0, my0, mx1, my1]

    Image.fromarray(head[..., [2, 1, 0, 3]]).save(os.path.join(OUT, '%s_%s_head.png' % (name, view)))
    Image.fromarray(face_layer[..., [2, 1, 0, 3]]).save(os.path.join(OUT, '%s_%s_face.png' % (name, view)))

    cys = np.nonzero(alpha.max(1) > 0)[0]
    content_top = float(cys.min()) if len(cys) else 0.0
    # the brow: the top of the eyes, i.e. the topmost row of dark ink well inside the face block
    fxx0, fyy0, fxx1, fyy1 = [int(round(v * SCALE)) for v in
                              (face[0] - x0, face[1] - y0, face[2] - x0, face[3] - y0)]
    ins = np.zeros(head.shape[:2], bool)
    ins[min(fyy0 + 8, head.shape[0]):max(fyy1 - 8, 0), min(fxx0 + 8, head.shape[1]):max(fxx1 - 8, 0)] = True
    ink = (head[..., :3].max(2) < 80) & (head[..., 3] > 40) & ins
    rows = [y for y in range(head.shape[0]) if ink[y].sum() > 10]
    eye_top = float(rows[0]) if rows else float(top)
    px = (chin[0] - x0) * SCALE
    py = (chin[1] - y0) * SCALE
    top = (face[1] - y0) * SCALE                      # top of the face block: the skull under the hair
    info = dict(pivot=[float(px), float(py)], px_per_h=float(PX_PER_H_SHEET * SCALE),
                box=[int(v) for v in (x0, y0, x1, y1)],
                skull_top=float(top), content_top=content_top, eye_top=eye_top,
                face_half=float((face[2] - face[0]) * SCALE / 2.0), chin=float(py), size=[int(w * SCALE), int(h * SCALE)],
                mouth=mouth_box)
    return info


def build(name='yassin'):
    os.makedirs(OUT, exist_ok=True)
    allv = {}
    for view in SLICES:
        allv[view] = cut(view, name)
    p = os.path.join(OUT, '%s_head.json' % name)
    json.dump(allv, open(p, 'w'), indent=1)
    print('wrote', p)
    for v, i in allv.items():
        print(' ', v, 'pivot', [round(x, 1) for x in i['pivot']], 'skull_top', round(i['skull_top'], 1),
              'size', i['size'], 'mouth', i['mouth'])
    return allv


if __name__ == '__main__':
    build()
