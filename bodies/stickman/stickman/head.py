"""Head layers cut from the approved drawing: face (box, ears-free), hair, and three mouth states. PNGs are written once
to characters/slim/head/ and can be replaced by hand; the engine only reads them."""
import os, json, numpy as np, cv2
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, 'characters', 'slim', 'head')
SPEC = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'spec.json')))
CROP = {'front': (20, 45, 385, 413), "side": (398, 45, 750, 413), "back": (770, 45, 1135, 413)}
MOUTH = {'front': (150, 352, 214, 400), 'side': (672, 355, 701, 398)}
EYES = {'front': (150, 258, 280, 340), 'side': (660, 252, 697, 338)}

def cut():
    sheet = np.array(Image.open(os.path.join(ROOT, 'ref', 'turnaround.png')).convert('RGB'))
    for view, (x0, y0, x1, y1) in CROP.items():
        a = sheet[y0:y1, x0:x1].copy(); h, w = a.shape[:2]
        light = (a.min(2) > 225).astype(np.uint8)
        _, lab = cv2.connectedComponents(light, connectivity=4)
        edge = set(lab[0])|set(lab[-1])|set(lab[:, 0])|set(lab[:, -1])
        alpha = np.where(np.isin(lab, list(edge-{0})) & (light > 0), 0, 255).astype(np.uint8)
        alpha[-2:, :] = np.where(sheet[y1-2:y1, x0:x1].max(2) < 120, alpha[-2:, :], 0)    # the neck below the chin stays out
        dark = (a.max(2) < 75).astype(np.uint8)
        core = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
        hair = cv2.dilate(core, np.ones((9, 9), np.uint8)) & dark
        n, l, st, _ = cv2.connectedComponentsWithStats(hair)
        hair = (l == 1+np.argmax(st[1:, 4])).astype(np.uint8)
        full = np.dstack([a, alpha])
        nomouth = a.copy()
        for name, boxes in (('mouth', MOUTH),):
            if view not in boxes: continue
            bx0, by0, bx1, by1 = boxes[view]
            region = np.zeros((h, w), np.uint8); region[by0-y0:by1-y0, bx0-x0:bx1-x0] = 1
            sub = a.astype(int)
            skin = (sub[..., 0] > 170) & (sub[..., 1] > 100) & (sub[..., 2] < 110)
            m = cv2.dilate(((~skin) & (alpha > 0) & (region > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) & region
            nomouth = cv2.inpaint(a, m*255, 5, cv2.INPAINT_TELEA)
            ys, xs = np.nonzero(m)
            if len(ys):
                piece = np.dstack([a, (m*255).astype(np.uint8)])[ys.min():ys.max()+1, xs.min():xs.max()+1]
                for state, k in (('open', 1.0), ('half', 0.55), ('closed', 0.0)):
                    layer = np.zeros((h, w, 4), np.uint8)
                    if k:
                        r = cv2.resize(piece, (piece.shape[1], max(3, int(piece.shape[0]*k))), interpolation=cv2.INTER_AREA)
                        layer[ys.min():ys.min()+r.shape[0], xs.min():xs.min()+r.shape[1]] = r
                    else:
                        p0 = (int(xs.min())+2, int(ys.min())+6); p2 = (int(xs.max())-2, int(ys.min())+3); p1 = ((p0[0]+p2[0])//2, int(ys.min())+10)
                        cv2.polylines(layer, [np.array([p0, p1, p2])], False, (40, 20, 18, 255), 4, cv2.LINE_AA)
                    Image.fromarray(layer).save(os.path.join(DIR, '%s_mouth_%s.png' % (view, state)))
        Image.fromarray(np.dstack([nomouth, alpha])).save(os.path.join(DIR, view+'_head.png'))
        hl = full.copy(); hl[..., 3] = np.minimum(alpha, hair*255)
        Image.fromarray(hl).save(os.path.join(DIR, view+'_hair.png'))

_c = {}
def layer(name):
    if name not in _c:
        p = os.path.join(DIR, name+'.png')
        if not os.path.exists(os.path.join(DIR, 'front_head.png')): cut()
        _c[name] = np.asarray(Image.open(p).convert('RGBA')).astype(np.float32) if os.path.exists(p) else None
    return _c[name]

def compose(view, mouth='closed'):
    """-> (RGBA float, pivot px (chin centre), pixels per H)"""
    out = layer(view+'_head').copy()
    m = layer('%s_mouth_%s' % (view, mouth))
    if m is not None:
        a = m[..., 3:4]/255.0; out[..., :3] = m[..., :3]*a+out[..., :3]*(1-a)
    px, py = SPEC['head_pivot_px'][view]
    return out, (px-CROP[view][0], py-CROP[view][1]), 1166.0


# ---------------------------------------------------------------- the fitted head (yassin_head.json)
FITP = os.path.join(DIR, 'yassin_head.json')
FIT = json.load(open(FITP)) if os.path.exists(FITP) else {}


SET = 'yassin'          # the engine's fallback head: his turnaround. A character file names the real one.
EXPR = 'talk_neutral'
CHAR_DIR = os.path.join(ROOT, 'characters', 'slim', 'characters')
CHAR = None             # the character file last applied (see load_character)
_CHAR_CACHE = {}
# every head set on the line is a directory of <view>_<expression>.png on one canvas, plus a
# <set>_head.json with its fit. yassin2 is the boy; ragab is the old man. Both are cut out of the
# drawings they sent, and both are drawn by this code: the set name is the only thing that changes.
def _set_dir(name):
    return os.path.join(DIR, name)


def _set_fit(name):
    p = os.path.join(DIR, name, '%s_head.json' % name)
    return json.load(open(p, encoding='utf-8'))['views'] if os.path.exists(p) else {}


DIR2 = _set_dir(SET)                     # the set in use, and its fit
FIT2 = _set_fit(SET)


HAT_DEFAULT = True      # may an outfit's own hat be drawn when no character file says otherwise?
HAT = HAT_DEFAULT       # the live answer. One switch, one truth: a character file answers for its
                        # character (characters/slim/characters/yassin.json: "hat": false, so no hat
                        # comes back on him even if an outfit later names one), and an outfit with no
                        # character file falls back to HAT_DEFAULT for its own hat (thobe, police, thief)
NECK = None             # the neck's colour: his face, not the rig's white body skin (Main, 30 Dec)
_RIG = None             # the mouth and eye pieces cut from his own layers (tools/yassin_face_rig.py)
_RIG_IMG = {}
_NECK_CACHE = {}


def face_colour():
    """the most common colour in the middle of his face, straight off his own layer"""
    if 'c' in _NECK_CACHE: return _NECK_CACHE['c']
    from collections import Counter
    a = np.asarray(Image.open(os.path.join(DIR2, 'front_talk_neutral.png')).convert('RGBA'))
    hh, ww = a.shape[:2]
    sub = a[int(hh * 0.45):int(hh * 0.75), int(ww * 0.30):int(ww * 0.70)]
    px = [tuple(int(v) for v in p[:3]) for p in sub.reshape(-1, 4) if p[3] > 200]
    c = Counter(px).most_common(1)[0][0]
    _NECK_CACHE['c'] = c
    return c


def _neck():
    global NECK
    NECK = face_colour() if os.path.exists(os.path.join(DIR2, 'front_talk_neutral.png')) else None


def set_head(name, expr=None, hat=None):
    global SET, EXPR, HAT, DIR2, FIT2, _RIG
    if name != SET:                       # a different set: its own directory, its own fit, its
        DIR2 = _set_dir(name)             # own rig. Nothing from the last one is carried over.
        FIT2 = _set_fit(name)
        _RIG = None
        _RIG_IMG.clear()
        _NECK_CACHE.clear()
    SET = name
    if expr: EXPR = expr
    if hat is not None: HAT = bool(hat)
    _neck()


def clear_character():
    """an outfit with no character file: undo a character's hat rule, so one character's ban cannot
    leak onto another costume's own hat. A caller's own hat= stands; only a file's answer is undone."""
    global CHAR
    if CHAR:
        set_head(SET, None, HAT_DEFAULT)
    CHAR = None


def load_character(name, expr=None):
    """apply a character file: which head set, which expression, whether a hat may be drawn on him.
    characters/slim/characters/<name>.json. The outfit he wears names the file, so a shot that
    dresses him in the winter outfit gets this without anyone calling set_head.

    The expression is a property of the shot, so it is only taken from the file when the head set
    actually changes (the first frame of a shot, or a different character); after that the caller's
    expression stands and a per-frame draw.character cannot overwrite it."""
    global CHAR
    if name in _CHAR_CACHE:
        c = _CHAR_CACHE[name]
    else:
        p = os.path.join(CHAR_DIR, name + '.json')
        if not os.path.exists(p):
            raise FileNotFoundError('no character file: %s' % p)
        c = json.load(open(p, encoding='utf-8'))
        _CHAR_CACHE[name] = c
    CHAR = c
    before = SET
    set_head(c.get('head_set', SET), None, c.get('hat', HAT_DEFAULT))
    if expr is not None:
        set_head(SET, expr, HAT)
    elif before != SET:
        set_head(SET, c.get('expression'), HAT)
    return c


def _rig():
    global _RIG
    if _RIG is None:
        p = os.path.join(DIR2, 'rig', 'rig.json')
        _RIG = json.load(open(p)) if os.path.exists(p) else {}
    return _RIG


def _rig_img(name):
    if name not in _RIG_IMG:
        _RIG_IMG[name] = np.asarray(
            Image.open(os.path.join(DIR2, 'rig', name)).convert('RGBA')).astype(np.float32)
    return _RIG_IMG[name]


def rig_ready(view):
    """is there a mouth and eye rig for this view? (tools/yassin_face_rig.py --build makes it)"""
    r = _rig()
    return bool(r.get('ready', {}).get(view)) and view in r.get('views', {}) \
        and os.path.exists(os.path.join(DIR2, 'rig', 'base_%s.png' % view))


def rig_compose(view, shape=None, eyes='open', gaze=(0.0, 0.0)):
    """his neutral head with the mouth and the eyes put back one frame at a time, so a mouth can
    change per syllable and the lids can close. Every piece is his own art, cut from his layers."""
    v = _rig()['views'][view]
    mouth_ok = bool(v.get('mouth_ready', True)) and bool(shape)
    out = _rig_img(('base_%s.png' if mouth_ok else 'base_mouth_%s.png') % view).copy()
    hpx = float(FIT2[view]['px_per_h'])

    def over(name, dx=0.0, dy=0.0):
        d = v['patches'].get(name)
        if d is None:
            return
        p = _rig_img(name)
        x, y = int(round(d['x'] + dx)), int(round(d['y'] + dy))
        h, w = p.shape[:2]; H, W = out.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        px = p[y0 - y:y1 - y, x0 - x:x1 - x]
        a = px[..., 3:4] / 255.0
        roi = out[y0:y1, x0:x1]
        roi[..., :3] = px[..., :3] * a + roi[..., :3] * (1 - a)
        roi[..., 3:4] = np.maximum(roi[..., 3:4], px[..., 3:4])

    if mouth_ok:
        over('mouth_%s_%s.png' % (shape, view))
    gx, gy = (gaze or (0.0, 0.0))
    for i in range(len(v['eyes'])):
        over('eye_%s_%s_%d.png' % (eyes, view, i), gx * hpx, -gy * hpx)
    return out


def compose2(view, mouth='closed', hair=True, shape=None, eyes='open', gaze=(0.0, 0.0)):
    if FIT2 and view in FIT2:
        i = FIT2[view]
        want_rig = bool(shape) or eyes != 'open' or (gaze and (gaze[0] or gaze[1]))
        if want_rig and rig_ready(view) and EXPR == 'talk_neutral':
            a = rig_compose(view, shape, eyes, gaze)
        else:
            a = np.asarray(Image.open(os.path.join(DIR2, '%s_%s.png' % (view, EXPR))).convert('RGBA')).astype(np.float32)
        bx, by = i['box0']
        return np.dstack([a[..., :3], a[..., 3]]), (i['pivot'][0] - bx, i['pivot'][1] - by), float(i['px_per_h'])
    """The head as drawn, or the same head with the hair hidden under a hat, with the mouth swapped
    in. Returns RGB + alpha, the same order the engine canvas uses, the chin pivot in layer px, and
    the layer's px per H. Layers come from headfit.py, so face, hair and mouth share one box."""
    info = FIT[view]
    p = os.path.join(DIR, 'yassin_%s_%s.png' % (view, 'head' if hair else 'face'))
    a = np.asarray(Image.open(p).convert('RGBA')).astype(np.float32)
    out = np.dstack([a[..., :3], a[..., 3]])
    mp = os.path.join(DIR, 'yassin_%s_mouth_%s.png' % (view, mouth))
    if mouth and os.path.exists(mp):
        m = np.asarray(Image.open(mp).convert('RGBA')).astype(np.float32)
        al = m[..., 3:4] / 255.0
        out[..., :3] = m[..., :3] * al + out[..., :3] * (1 - al)
    return out, tuple(info['pivot']), float(info['px_per_h'])


def geom(view):
    if FIT2 and view in FIT2:
        i = FIT2[view]
        return dict(top=i['top'], skull=i['brow'], half_w=i['half_w'], eye=i['eye'],
                    brow=i['brow'], face_half=i['face_half'], over_hair=True,
                    hat_w=i.get('hat_w'), hat_cx=i.get('hat_cx') or 0.0)
    """the head's own measurements, in H above the chin: the top of the art, the top of the skull
    under the hair, and the half width - what a hat has to fit to"""
    i = FIT[view]; hp = float(i['px_per_h']); py = i['pivot'][1]
    return dict(top=(py - i['content_top']) / hp, skull=(py - i['skull_top']) / hp,
                half_w=(i['size'][0] / 2.0) / hp, eye=(py - i.get('eye_top', i['skull_top'])) / hp,
                face_half=i.get('face_half', i['size'][0] / 2.0) / hp)
