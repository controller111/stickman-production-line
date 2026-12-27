#!/usr/bin/env python3
"""Put the user's wig (films/qanaa/assets/girl_short_wig_only.svg) on the head layers.

The wig file holds three outlines in one group: front, side, back (straight-line paths only).
For each view the head layer is rebuilt as: face box (skin) + the eyes/nose carried over from the
pre-wig layer + the wig drawn on top at 4x and downsampled, so the linework stays crisp at 720p.

The side is NOT matched box-for-box. The side face box in the drawing is only 104 units wide
(a profile), while the film's head is a square box ~224 px deep: matching those 1:1 blew the side
wig up to 2.15x and swallowed the face. The side wig is scaled off the head box instead.

python tools/qanaa_wig.py                 -> writes the head layers
python tools/qanaa_wig.py --try 1.1 1.25 1.4   -> writes variant previews to /tmp/wig_try
"""
import os, re, sys, io, json, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SVG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'girl_short_wig_only.svg')
DIR = os.path.join(ROOT, 'characters', 'slim', 'head')
SS = 4
FILL, STROKE = (0x3B, 0x23, 0x14, 255), (0x1A, 0x0F, 0x08, 255)

FACE_REF = {'front': (262, 303, 424, 456), 'side': (1050, 283, 1154, 458)}
PATHS = {'front': [0], 'side': [2], 'back': [1]}
EAR = {'side': [3]}                     # the 4th path in the file is the ear cut-out
# the side eye is drawn touching the old fringe, so it is taken from its own window instead of
# from the component filter below (the fringe part in the window ends up under the new wig)
EYE_WIN = {'side': (326, 226, 391, 302)}
# the drawing leaves a small gap between the fringe tip and the front lock; at 720p it reads as a
# hole in the hair, so it is closed with the same fill
NOTCH = {'side': [[(1130, 283), (1164, 270), (1167, 320), (1166, 346), (1144, 346), (1140, 292)]]}
BASE_REV = '06eeb86'            # the head layers as they were before any wig went on

# front: the approved look — the wig's face box maps onto the head box 1:1
FRONT = dict(mode='face', dx=0.0, dy=0.0)
# side: scale off the head box; the wig's front edge lands just past the face front,
# and its top sits above the skull by a fraction of the head height
SIDE = dict(scale=1.30, front_over=0.0, drop=0.60)
if os.environ.get('QANAA_SIDE'):                     # "scale,drop" for trying a placement
    _sc, _dr = [float(v) for v in os.environ['QANAA_SIDE'].split(',')]
    SIDE = dict(scale=_sc, front_over=0.0, drop=_dr)
# head.py's CROP is fixed in the engine file; the head layers moved, so the pivot shift is kept
# here and applied by the scripts that render
CROP_BASE = {'front': (-32.4, -4.7), 'side': (172.4, -4.3)}


def git_show(view):
    b = subprocess.check_output(['git', '-C', ROOT, 'show', '%s:bodies/stickman/characters/slim/head/%s_head.png' % (BASE_REV, view)])
    return np.array(Image.open(io.BytesIO(b)).convert('RGBA'))


def git_mouth(view, state):
    b = subprocess.check_output(['git', '-C', ROOT, 'show', '%s:bodies/stickman/characters/slim/head/%s_mouth_%s.png' % (BASE_REV, view, state)])
    return Image.open(io.BytesIO(b)).convert('RGBA')


def paths():
    s = open(SVG).read()
    out = []
    for d in re.findall(r'<path d="([^"]+)"', s):
        nums = [float(v) for v in re.findall(r'-?\d+\.?\d*', d)]
        out.append(np.array(nums).reshape(-1, 2))
    return out


def skin_box(a):
    al = a[..., 3]
    skin = (a[..., 0] > 180) & (a[..., 1] > 90) & (a[..., 1] < 200) & (a[..., 2] < 120) & (al > 0)
    ys, xs = np.nonzero(skin)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def face_marks(a, box, view=None):
    """eyes and nose from the old layer: dark pixels inside the face box, minus the old fringe.
    The fringe is the component that touches the box's top edge; small isolated marks are kept.
    A view listed in EYE_WIN also keeps every dark pixel in that window, because its eye is
    drawn touching the fringe."""
    x0, y0, x1, y1 = box
    sub = a[y0:y1, x0:x1]
    dark = ((sub[..., 3] > 0) & (sub[..., :3].max(2) < 110))
    n, lab = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)
    drop = set(lab[0])
    keep = dark & ~np.isin(lab, list(drop - {0}))
    for c in range(1, n):
        m = lab == c
        if not (keep & m).any():
            continue
        ys, xs = np.nonzero(m)
        if (ys.max() - ys.min() + 1) > 0.40 * (y1 - y0) or (xs.max() - xs.min() + 1) > 0.45 * (x1 - x0):
            keep &= ~m
    win = EYE_WIN.get(view)
    if win:
        wx0, wy0, wx1, wy1 = win
        bw_ = np.zeros_like(keep)
        bw_[max(0, wy0 - y0):max(0, wy1 - y0), max(0, wx0 - x0):max(0, wx1 - x0)] = True
        keep |= dark & bw_
    ys, xs = np.nonzero(keep)
    if len(ys) == 0:
        return None
    return keep, (x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1)


def build(view, P, params, out_path=None):
    base = git_show(view)
    bx0, by0, bx1, by1 = skin_box(base)
    bw, bh = bx1 - bx0, by1 - by0
    col = tuple(int(v) for v in base[(by0 + by1) // 2, bx0 + bw // 2, :3])
    rx0, ry0, rx1, ry1 = FACE_REF[view]
    pts = np.vstack([P[i] for i in PATHS[view]])
    px0, py0, px1, py1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()

    if params['mode'] == 'face':
        s = bw / float(rx1 - rx0)
        ox = bx0 + params['dx'] - rx0 * s
        oy = by0 + params['dy'] - ry0 * s
    else:
        s = params['scale']
        ox = (bx1 + params['front_over'] * bw) - px1 * s
        if params.get('drop') is not None:      # hair ends this far below the chin, as in the front
            oy = (by1 + params['drop'] * bh) - py1 * s
        else:
            oy = (by0 - params['lift'] * bh) - py0 * s

    X0 = min(px0 * s + ox, bx0) - 8
    X1 = max(px1 * s + ox, bx1) + 8
    Y0 = min(py0 * s + oy, by0) - 8
    Y1 = max(py1 * s + oy, by1) + 8
    W, H = int(round(X1 - X0)), int(round(Y1 - Y0))
    cv = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(cv)
    fx0, fy0 = (bx0 - X0) * SS, (by0 - Y0) * SS
    fx1, fy1 = (bx1 - X0) * SS, (by1 - Y0) * SS
    d.rectangle([fx0, fy0, fx1 - 1, fy1 - 1], fill=col + (255,))

    fm = face_marks(base, (bx0, by0, bx1, by1), view)
    if fm is not None:
        keep, (mx0, my0, mx1, my1) = fm
        crop = np.zeros((my1 - my0, mx1 - mx0, 4), np.uint8)
        crop[..., :3] = base[my0:my1, mx0:mx1, :3]
        crop[..., 3] = np.where(keep[my0 - by0:my1 - by0, mx0 - bx0:mx1 - bx0], 255, 0)
        mi = Image.fromarray(crop).resize((int(round((mx1 - mx0) * SS)), int(round((my1 - my0) * SS))), Image.LANCZOS)
        cv.alpha_composite(mi, (int(round((mx0 - X0) * SS)), int(round((my0 - Y0) * SS))))
        d = ImageDraw.Draw(cv)

    for i in PATHS[view]:
        q = [((px_ * s + ox - X0) * SS, (py_ * s + oy - Y0) * SS) for px_, py_ in P[i]]
        d.polygon(q, fill=FILL)
        d.line(q + [q[0]], fill=STROKE, width=max(1, int(round(3 * s * SS))), joint='curve')
    for i in EAR.get(view, []):                 # the ear shows through the wig
        q = [((px_ * s + ox - X0) * SS, (py_ * s + oy - Y0) * SS) for px_, py_ in P[i]]
        d.polygon(q, fill=col + (255,))
        d.line(q + [q[0]], fill=STROKE, width=max(1, int(round(2 * s * SS))), joint='curve')
    # the drawing leaves a thin gap where the fringe tip meets the front lock; at 720p it reads as
    # a hole in the hair, so any transparent pocket that the background cannot reach is filled
    lay = np.array(cv)
    tr = (lay[..., 3] == 0).astype(np.uint8)
    ff = tr.copy(); mk = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mk, (0, 0), 2)
    hole = (tr == 1) & (ff != 2)
    lay[hole] = FILL
    cv = Image.fromarray(lay)
    cv = cv.resize((W, H), Image.LANCZOS)
    if out_path is None:
        cv.save(os.path.join(DIR, '%s_head.png' % view))
        dx, dy = int(round(-X0)), int(round(-Y0))     # the mouth layers live in the old canvas
        for state in ('closed', 'half', 'open'):
            m = git_mouth(view, state)
            nw = Image.new('RGBA', cv.size, (0, 0, 0, 0))
            nw.paste(m, (dx, dy), m)
            nw.save(os.path.join(DIR, '%s_mouth_%s.png' % (view, state)))
    else:
        cv.save(out_path)
    print('%s canvas %dx%d face %s scale %.3f  origin %.1f,%.1f  crop %.1f,%.1f' % (
        view, W, H, (bx0, by0, bx1, by1), s, X0, Y0, CROP_BASE[view][0] + X0, CROP_BASE[view][1] + Y0))
    p_ = os.path.join(DIR, 'head_crop.json')
    cur = json.load(open(p_)) if os.path.exists(p_) else {}
    cur[view] = [round(CROP_BASE[view][0] + X0, 1), round(CROP_BASE[view][1] + Y0, 1)]
    json.dump(cur, open(p_, 'w'))
    return dict(view=view, canvas=(W, H), face=(bx0, by0, bx1, by1), origin=(X0, Y0))


if __name__ == '__main__':
    P = paths()
    if '--try' in sys.argv:
        os.makedirs('/tmp/wig_try', exist_ok=True)
        for spec in sys.argv[sys.argv.index('--try') + 1:]:
            sc, dr = [float(v) for v in spec.split(',')]
            build('side', P, dict(mode='box', scale=sc, front_over=0.0, drop=dr), '/tmp/wig_try/side_%.2f_%.2f.png' % (sc, dr))
    elif '--all' in sys.argv:
        build('front', P, FRONT)
        build('side', P, dict(mode='box', **SIDE))
    else:
        build('side', P, dict(mode='box', **SIDE))
