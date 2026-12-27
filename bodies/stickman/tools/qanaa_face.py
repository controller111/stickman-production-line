#!/usr/bin/env python3
"""Draw the user's expression sheet (eyes + brows + mouth per expression) and put the face on
the head layers.

The sheet `films/qanaa/assets/expressions_eyes_mouth_brows_only.svg` holds 20 groups:
front-<expr> and side-<expr> for neutral, happy, sad, angry, surprised, fear, crying, laughing,
sleeping, talking. Each group is a few paths (brows, mouth) plus ellipses/circles (eyes).

This module renders one group into its own RGBA canvas at SS times the sheet's own scale, and
can compose the head layers the engine reads (skin box + ear + wig + the sheet's face).

Nothing here edits an engine file: the render scripts point headlib.DIR / headlib.CROP at what
this module writes, the same way qanaa_20s.py already overrides headlib.CROP.

    python tools/qanaa_face.py --sheet          -> /downloads/expr_sheet.png (all 20 groups)
    python tools/qanaa_face.py --build          -> characters/slim/head_svg/ layers + head_crop.json
"""
import os, re, sys, json, io, subprocess, math
import numpy as np, cv2
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHEET = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'expressions_eyes_mouth_brows_only.svg')
WIG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'girl_short_wig_only.svg')
OUTDIR = os.path.join(ROOT, 'characters', 'slim', 'head_svg')
SS = 4                                  # the whole head layer is drawn at 4x and downsampled
BASE_REV = '06eeb86'                    # head layers before any wig went on

# ---------------------------------------------------------------- svg parsing

TOK = re.compile(r'[MLQCZmlqcz]|-?\d+\.?\d*(?:e-?\d+)?')


def parse_path(d):
    """-> list of ('M',[(x,y)]) / ('L',[(x,y)]) / ('Q',[(x,y),(x,y)]) / ('Z',[])"""
    t = TOK.findall(d)
    i, cmd, out, cur = 0, None, [], (0.0, 0.0)
    while i < len(t):
        if t[i].isalpha():
            cmd = t[i]; i += 1
            if cmd in 'Zz':
                out.append(('Z', []))
            continue
        nums = []
        while i < len(t) and not t[i].isalpha():
            nums.append(float(t[i])); i += 1
        c = cmd.upper()
        if c == 'M':
            cur = (nums[0], nums[1]); out.append(('M', [cur]))
            for j in range(2, len(nums), 2):                      # implicit lineto
                cur = (nums[j], nums[j + 1]); out.append(('L', [cur]))
        elif c == 'L':
            for j in range(0, len(nums), 2):
                cur = (nums[j], nums[j + 1]); out.append(('L', [cur]))
        elif c == 'Q':
            for j in range(0, len(nums), 4):
                out.append(('Q', [(nums[j], nums[j + 1]), (nums[j + 2], nums[j + 3])]))
                cur = (nums[j + 2], nums[j + 3])
    return out


def flatten(ops, n=14):
    """path -> list of points, quadratic beziers flattened"""
    pts, cur = [], None
    for cmd, args in ops:
        if cmd in 'ML':
            cur = args[0]; pts.append(cur)
        elif cmd == 'Q':
            c, e = args
            if cur is None:
                cur = c
            for k in range(1, n + 1):
                u = k / n
                pts.append(((1 - u) ** 2 * cur[0] + 2 * u * (1 - u) * c[0] + u * u * e[0],
                            (1 - u) ** 2 * cur[1] + 2 * u * (1 - u) * c[1] + u * u * e[1]))
            cur = e
    return pts


def groups(sheet=SHEET):
    """-> {id: [dict(kind='path'|'ellipse'|'circle', ...)]}"""
    s = open(sheet, encoding='utf-8').read()
    out = {}
    for gid, body in re.findall(r'<g id="([^"]+)">(.*?)</g>', s, re.S):
        items = []
        for d in re.findall(r'<path[^>]*d="([^"]+)"([^/>]*)', body):
            style = d[1]
            items.append(dict(kind='path', pts=flatten(parse_path(d[0])),
                              fill=(re.search(r'fill="([^"]+)"', style) or [None, 'none'])[1],
                              stroke=(re.search(r'stroke="([^"]+)"', style) or [None, '#111'])[1],
                              w=float((re.search(r'stroke-width="([^"]+)"', style) or [None, '6'])[1])))
        for m in re.finditer(r'<ellipse cx="([\d.]+)" cy="([\d.]+)" rx="([\d.]+)" ry="([\d.]+)"([^/>]*)', body):
            items.append(dict(kind='ellipse', cx=float(m.group(1)), cy=float(m.group(2)),
                              rx=float(m.group(3)), ry=float(m.group(4)),
                              fill=(re.search(r'fill="([^"]+)"', m.group(5)) or [None, 'white'])[1],
                              stroke=(re.search(r'stroke="([^"]+)"', m.group(5)) or [None, '#111'])[1],
                              w=float((re.search(r'stroke-width="([^"]+)"', m.group(5)) or [None, '5'])[1])))
        for m in re.finditer(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="([\d.]+)"([^/>]*)', body):
            items.append(dict(kind='circle', cx=float(m.group(1)), cy=float(m.group(2)), r=float(m.group(3)),
                              fill=(re.search(r'fill="([^"]+)"', m.group(4)) or [None, '#111'])[1],
                              stroke=(re.search(r'stroke="([^"]+)"', m.group(4)) or [None, 'none'])[1],
                              w=float((re.search(r'stroke-width="([^"]+)"', m.group(4)) or [None, '0'])[1])))
        out[gid] = items
    return out


def col(c, default=None):
    if c is None:
        return default
    c = c.strip()
    if c == 'none':
        return None
    if c.startswith('#'):
        h = c[1:]
        if len(h) == 3:
            h = ''.join(ch * 2 for ch in h)
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
    return {'white': (255, 255, 255, 255), 'black': (17, 17, 17, 255)}.get(c, (17, 17, 17, 255))


def render_group(items, scale=1.0, pad=6):
    """-> (RGBA image, origin) where origin is the sheet coordinate of the image's top-left"""
    xs, ys = [], []
    for it in items:
        if it['kind'] == 'path':
            a = np.asarray(it['pts'], float); xs += [a[:, 0].min(), a[:, 0].max()]; ys += [a[:, 1].min(), a[:, 1].max()]
        elif it['kind'] == 'ellipse':
            xs += [it['cx'] - it['rx'], it['cx'] + it['rx']]; ys += [it['cy'] - it['ry'], it['cy'] + it['ry']]
        else:
            xs += [it['cx'] - it['r'], it['cx'] + it['r']]; ys += [it['cy'] - it['r'], it['cy'] + it['r']]
    x0, y0, x1, y1 = min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
    W, H = int(math.ceil((x1 - x0) * scale)), int(math.ceil((y1 - y0) * scale))
    img = Image.new('RGBA', (W * SS // 1, H * SS // 1), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    k = scale * SS
    P = lambda p: ((p[0] - x0) * k, (p[1] - y0) * k)
    for it in items:
        fill, stroke = col(it['fill']), col(it['stroke'])
        w = max(1, int(round(it['w'] * k)))
        if it['kind'] == 'path':
            q = [P(p) for p in it['pts']]
            if fill and len(q) > 2:
                d.polygon(q, fill=fill)
            if stroke:
                d.line(q, fill=stroke, width=w, joint='curve')
        elif it['kind'] == 'ellipse':
            box = [P((it['cx'] - it['rx'], it['cy'] - it['ry'])), P((it['cx'] + it['rx'], it['cy'] + it['ry']))]
            box = [box[0][0], box[0][1], box[1][0], box[1][1]]
            d.ellipse(box, fill=fill, outline=stroke, width=w)
        else:
            box = [P((it['cx'] - it['r'], it['cy'] - it['r'])), P((it['cx'] + it['r'], it['cy'] + it['r']))]
            d.ellipse([box[0][0], box[0][1], box[1][0], box[1][1]], fill=fill, outline=stroke, width=w)
    img = img.resize((max(1, int(round(W))), max(1, int(round(H)))), Image.LANCZOS)
    return img, (x0, y0)


def feature_boxes(items):
    """split a group into brow / eye / mouth parts by geometry: eyes are ellipses, the lowest path
    is the mouth, the rest is the brow"""
    eyes = [it for it in items if it['kind'] in ('ellipse', 'circle') and it.get('fill') != 'white']
    paths = [it for it in items if it['kind'] == 'path']
    paths.sort(key=lambda it: min(p[1] for p in it['pts']))
    return dict(eyes=eyes, brows=[it for it in paths if it not in paths[-1:]], mouth=paths[-1:])


if __name__ == '__main__':
    G = groups()
    if '--sheet' in sys.argv:
        tiles = []
        for gid in G:
            img, org = render_group(G[gid], 1.0)
            tiles.append((gid, img))
        w = max(t[1].width for t in tiles) + 10; h = max(t[1].height for t in tiles) + 30
        cols = 5; rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new('RGB', (w * cols, h * rows), (245, 245, 240))
        d = ImageDraw.Draw(sheet)
        for i, (gid, img) in enumerate(tiles):
            x, y = (i % cols) * w + 5, (i // cols) * h + 22
            sheet.paste(img, (x, y), img)
            d.text((x, y - 16), gid, fill=(0, 0, 0))
        sheet.save('/downloads/expr_sheet.png')
        print('wrote /downloads/expr_sheet.png', sheet.size)


# ---------------------------------------------------------------- head layers

def git_show(view):
    b = subprocess.check_output(['git', '-C', os.path.dirname(os.path.dirname(ROOT)),
                                 'show', '%s:bodies/stickman/characters/slim/head/%s_head.png' % (BASE_REV, view)])
    return np.array(Image.open(io.BytesIO(b)).convert('RGBA'))


def skin_box(a):
    al = a[..., 3]
    skin = (a[..., 0] > 180) & (a[..., 1] > 90) & (a[..., 1] < 200) & (a[..., 2] < 120) & (al > 0)
    ys, xs = np.nonzero(skin)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def wig_paths():
    s = open(WIG, encoding='utf-8').read()
    out = []
    for d in re.findall(r'<path d="([^"]+)"', s):
        nums = [float(v) for v in re.findall(r'-?\d+\.?\d*', d)]
        out.append(np.array(nums).reshape(-1, 2))
    return out


# the side wig ends in a thin spike below the hair mass (the strand the user saw hanging off her
# back); those four points are dropped and the outline is carried straight from the mass to the tail
SIDE_WIG_DROP = [(1043, 551), (1058, 571), (1070, 576), (1055, 549)]
WIG_PATHS = {'front': [0], 'side': [2], 'back': [1]}
EAR = {'side': [3]}
FACE_REF = {'front': (262, 303, 424, 456), 'side': (1050, 283, 1154, 458)}
CROP_BASE = {'front': (-32.4, -4.7), 'side': (172.4, -4.3)}
FILL, STROKE = (0x3B, 0x23, 0x14, 255), (0x1A, 0x0F, 0x08, 255)

# where the sheet's face sits on the head box. Side, measured on plate 04 (2048 px space):
# face box x 696-866 y 379-587, eye centre (730, 501) -> 0.20 in from the front edge, 0.58 down;
# eye 39 px tall on a 210 px face = 0.186. Mouth centre (718, 562) -> 0.13 in, 0.87 down.
SIDE_EYE = (float(os.environ.get('QF_EYE_X', '0.20')), float(os.environ.get('QF_EYE_Y', '0.586')))
SIDE_EYE_H = float(os.environ.get('QF_EYE_H', '0.186'))
# front: anchored on the drawn face in the base layer (eye centres 151/242, cy 268, 15x24)
FRONT_EYE_SPACING = 91.0
FRONT_EYE_Y = 268.0


def anchor(items):
    """the point every group in a view is laid out around: the eye centre"""
    for it in items:
        if it['kind'] == 'ellipse' and str(it['fill']).startswith('white'):
            return it['cx'], it['cy']
    # sleeping: no open eye; the closed eye is the 2nd path (brow, closed eye, mouth)
    paths = [it for it in items if it['kind'] == 'path']
    if len(paths) >= 2:
        a = np.asarray(paths[1]['pts'], float)
        return float(a[:, 0].mean()), float(a[:, 1].mean())
    raise ValueError('no anchor')


def paste_face(cv, items, scale, target, mode='eye', ref=None):
    """draw the sheet's features on the layer canvas, scaled by `scale` and centred so the group's
    eye centre lands on `target` (layer px). mode 'mouth' draws only the mouth."""
    ax, ay = ref if ref is not None else anchor(items)
    parts = feature_boxes(items)
    if mode == 'mouth':
        keep = parts['mouth']
    else:                                                   # eye + brow only; the mouth is its own layer
        keep = [it for it in items if it not in parts['mouth']]
    if mode == 'mouth' and not keep:
        return
    d = ImageDraw.Draw(cv)
    k = scale * SS
    P = lambda p: (((p[0] - ax) * scale + target[0]) * SS, ((p[1] - ay) * scale + target[1]) * SS)
    for it in keep:
        fill, stroke = col(it['fill']), col(it['stroke'])
        w = max(1, int(round(it['w'] * k)))
        if it['kind'] == 'path':
            q = [P(p) for p in it['pts']]
            if fill and len(q) > 2:
                d.polygon(q, fill=fill)
            if stroke:
                d.line(q + [q[0]] if (fill and len(q) > 2) else q, fill=stroke, width=w, joint='curve')
        elif it['kind'] == 'ellipse':
            p0, p1 = P((it['cx'] - it['rx'], it['cy'] - it['ry'])), P((it['cx'] + it['rx'], it['cy'] + it['ry']))
            d.ellipse([p0[0], p0[1], p1[0], p1[1]], fill=fill, outline=stroke, width=w)
        else:
            p0, p1 = P((it['cx'] - it['r'], it['cy'] - it['r'])), P((it['cx'] + it['r'], it['cy'] + it['r']))
            d.ellipse([p0[0], p0[1], p1[0], p1[1]], fill=fill, outline=stroke, width=w)


def build(view, G=None, outdir=None, save=True, write_crop=True):
    """-> dict(canvas, face, origin, pivot)"""
    G = G or groups()
    outdir = outdir or OUTDIR
    os.makedirs(outdir, exist_ok=True)
    base = git_show(view)
    bx0, by0, bx1, by1 = skin_box(base)
    bw, bh = bx1 - bx0, by1 - by0
    skin = tuple(int(v) for v in base[(by0 + by1) // 2, bx0 + bw // 2, :3])
    P = [p.copy() for p in wig_paths()]
    if view == 'side':                                    # drop the thin tail from the wig outline
        q = P[2]
        keep = [i for i, pt in enumerate(map(tuple, q)) if pt not in SIDE_WIG_DROP]
        P[2] = q[keep]
    pts = np.vstack([P[i] for i in WIG_PATHS[view]])
    px0, py0, px1, py1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    rx0, ry0, rx1, ry1 = FACE_REF[view]
    if view == 'front':
        s = bw / float(rx1 - rx0)                          # the wig's face box maps on the head box 1:1
        ox, oy = bx0 - rx0 * s, by0 - ry0 * s
    else:
        s = float(os.environ.get('QF_SIDE_SCALE', '1.30'))
        ox = bx1 - px1 * s                                 # wig front edge on the face front edge
        oy = (by1 + 0.45 * bh) - py1 * s                   # hair ends 0.45 of a face below the chin
    X0 = min(px0 * s + ox, bx0) - 8; X1 = max(px1 * s + ox, bx1) + 8
    Y0 = min(py0 * s + oy, by0) - 8; Y1 = max(py1 * s + oy, by1) + 8
    W, H = int(round(X1 - X0)), int(round(Y1 - Y0))
    cv = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(cv)
    d.rectangle([(bx0 - X0) * SS, (by0 - Y0) * SS, (bx1 - X0) * SS - 1, (by1 - Y0) * SS - 1], fill=skin + (255,))
    for i in WIG_PATHS[view]:
        q = [((x_ * s + ox - X0) * SS, (y_ * s + oy - Y0) * SS) for x_, y_ in P[i]]
        d.polygon(q, fill=FILL)
        d.line(q + [q[0]], fill=STROKE, width=max(1, int(round(3 * s * SS))), joint='curve')
    for i in EAR.get(view, []):
        q = [((x_ * s + ox - X0) * SS, (y_ * s + oy - Y0) * SS) for x_, y_ in P[i]]
        d.polygon(q, fill=skin + (255,))
        d.line(q + [q[0]], fill=STROKE, width=max(1, int(round(2 * s * SS))), joint='curve')
    lay = np.array(cv)                                    # close any pocket the outside cannot reach
    tr = (lay[..., 3] == 0).astype(np.uint8)
    ff = tr.copy(); mk = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mk, (0, 0), 2)
    lay[(tr == 1) & (ff != 2)] = FILL
    cv = Image.fromarray(lay)

    # ---- the face from the sheet
    depth, height = bx1 - bx0, by1 - by0
    if view == 'side':
        eye = (bx1 - SIDE_EYE[0] * depth, by0 + SIDE_EYE[1] * height)   # facing right: front edge = bx1
        scale = SIDE_EYE_H * height / 68.0                              # the sheet's eye is 68 units tall
    else:
        scale = FRONT_EYE_SPACING / 110.0                               # sheet's two eyes are 110 apart
        eye = ((bx0 + bx1) / 2.0, FRONT_EYE_Y + (0.0 if view == 'front' else 0.0))
    target = (eye[0] - X0, eye[1] - Y0)
    ne = '%s-neutral' % view
    paste_face(cv, G[ne], scale, target, 'eye')
    # mouths as their own layers, in the head layer's canvas
    mouths = {}
    for state, gid, k in (('closed', ne, 1.0), ('half', '%s-talking' % view, 0.62), ('open', '%s-talking' % view, 1.0)):
        m = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
        src = G[gid]
        ref = anchor(G[gid])
        if k != 1.0:                                       # a half-open mouth is the open one squeezed
            ax, ay = anchor(src)
            mp = feature_boxes(src)['mouth'][0]
            a = np.asarray(mp['pts'], float)
            cy = (a[:, 1].min() + a[:, 1].max()) / 2.0
            src = [dict(mp, pts=[(x_, cy + (y_ - cy) * k) for x_, y_ in a])] + \
                  [it for it in G[gid] if it['kind'] == 'ellipse' and str(it['fill']).startswith('#e5')]
        paste_face(m, src, scale, target, 'mouth', ref)
        mouths[state] = m
    # sleeping: the sheet's closed eye + its own brow, same mouth
    sl = Image.new('RGBA', (W * SS, H * SS), (0, 0, 0, 0))
    paste_face(sl, G['%s-sleeping' % view], scale, target, 'eye')

    if save:
        small = cv.resize((W, H), Image.LANCZOS)
        small.save(os.path.join(outdir, '%s_head.png' % view))
        for state, m in mouths.items():
            m.resize((W, H), Image.LANCZOS).save(os.path.join(outdir, '%s_mouth_%s.png' % (view, state)))
        # the sleeping eye goes on the head layer; the mouth layer stays the neutral one
        sl.resize((W, H), Image.LANCZOS).save(os.path.join(outdir, '%s_eye_sleep.png' % view))
        Image.new('RGBA', (W, H), (0, 0, 0, 0)).save(os.path.join(outdir, '%s_mouth_sleep.png' % view))
    # the pivot: the neck, under the back of the skull (plate 04: collar sits 0.64 of the face depth
    # back from the front edge) and the chin at the bottom of the face box
    if view == 'side':
        pvx = (bx1 - 0.64 * depth) - X0
    else:
        pvx = (bx0 + bx1) / 2.0 - X0
    pvy = by1 - Y0
    info = dict(view=view, canvas=(W, H), face=(bx0, by0, bx1, by1), origin=(X0, Y0),
                pivot=(pvx, pvy), scale=s)
    if save and write_crop:
        p_ = os.path.join(outdir, 'head_crop.json')
        cur = json.load(open(p_)) if os.path.exists(p_) else {}
        # the engine wants CROP[view] = (spec_px - pivot)
        from stickman import head as _h
        sx, sy = _h.SPEC['head_pivot_px'][view]
        cur[view] = [round(sx - pvx, 1), round(sy - pvy, 1)]
        json.dump(cur, open(p_, 'w'))
    return info


def apply(outdir=None):
    """point the engine's head loader at the layers this module wrote"""
    from stickman import head as headlib
    outdir = outdir or OUTDIR
    headlib.DIR = outdir
    headlib._c.clear()
    p_ = os.path.join(outdir, 'head_crop.json')
    crop = json.load(open(p_))
    for v, (cx, cy) in crop.items():
        headlib.CROP[v] = (cx, cy, headlib.CROP[v][2], headlib.CROP[v][3])
    return headlib
