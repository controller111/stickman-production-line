"""The skin and the clothes: everything is drawn as continuous outlined shapes over the joints, so no joint seams or rings."""
import math, json, os, numpy as np, cv2
from PIL import Image
from . import head as headlib, skin as S, solve, side, motion, front_back as fb
from masterbody import walk, scenebg
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIN, SHADE, INK, HAND = S.SKIN, S.SHADE, S.INK, S.HAND
NECK_UP, ANKLE_H, CHIN = 0.263, 0.071, 0.012
W_ARM, W_LEG, W_NECK, OL = 0.050, 0.068, 0.070, 0.0036
UX, VY = 1.55, NECK_UP/0.328              # torso details were laid out on the slim torso: widen and shorten
OUTFITS = json.load(open(os.path.join(ROOT, 'characters', 'master-body', 'outfits.json')))

class P:
    """the two helpers and the shoe outline the drawing code needs, at this body's shoe size"""
    NECK_UP = NECK_UP
    @staticmethod
    def rot(a): a = math.radians(a); return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    SHOE = [(x*1.45, y*1.34) for x, y in [(-.016, .014), (.012, .012), (.030, -.012), (.070, -.022), (.084, -.036), (.080, -.049), (.060, -.053), (-.010, -.053), (-.024, -.040), (-.024, -.012)]]
    @classmethod
    def shoe_low(cls, a): return float((np.array(cls.SHOE) @ cls.rot(a).T)[:, 1].min())

def up_of(O): return lambda p: place(np.asarray(p, float)*[UX, VY], O['pelvis'], O['torso'])

def _silhouette(img, anchor):
    """left/right extent (H) of the approved torso at heights above the hip"""
    rows = []
    for h in (.262, .245, .215, .18, .14, .10, .064, .03, .0, -.02):
        y = int(anchor[1]-h*1200)
        if 0 <= y < img.shape[0]:
            xs = np.nonzero(img[y, :, 3] > 127)[0]
            if len(xs): rows.append((h, (xs.min()-anchor[0])/1200, (xs.max()+1-anchor[0])/1200))
    return rows

_sil = {}
def silhouette(view):
    if view not in _sil:
        if view == 'side':
            body = side.build()[1]; img, org = side.kit_pieces(body)['torso']
        else:
            d = os.path.join(ROOT, 'characters', 'master-body', 'master', view)
            img = np.asarray(Image.open(os.path.join(d, 'torso.png')).convert('RGBA')); org = json.load(open(os.path.join(d, 'anchors.json')))['torso']
        _sil[view] = _silhouette(img, org)
    return _sil[view]

def rgb(h): return tuple(int(h[i:i+2], 16) for i in (1, 3, 5))
def dk(c, k=0.82): return tuple(int(v*k) for v in c)
V = lambda *a: np.array(a, float)

class Canvas:
    def __init__(self, img, origin, hpx):
        self.a, self.o, self.h = img, origin, hpx          # RGB uint8 canvas, screen px of world (0,0), px per H
    def px(self, pts): pts = np.asarray(pts, float).reshape(-1, 2); return np.round((self.o+pts*[self.h, -self.h])*16).astype(np.int32)
    def t(self, w): return max(1, int(round(w*self.h)))
    def poly(self, pts, fill, ol=OL):
        q = [self.px(pts)]; cv2.fillPoly(self.a, q, fill, cv2.LINE_AA, 4)
        if ol: cv2.polylines(self.a, q, True, INK, self.t(ol), cv2.LINE_AA, 4)
    def line(self, pts, col, w): cv2.polylines(self.a, [self.px(pts)], False, col, self.t(w), cv2.LINE_AA, 4)
    def tube(self, pts, w, col, ol=OL):
        self.line(pts, INK, w+2*ol); self.line(pts, col, w)
    def ball(self, c, r, fill, ol=OL):
        a = np.linspace(0, 2*math.pi, 28); self.poly(np.asarray(c)+np.stack([np.cos(a), np.sin(a)], 1)*r, fill, ol)

def limb(a, b, c, soft=0.28):
    """one continuous path through root-mid-end with a rounded joint -> this is the skin over the bones"""
    a, b, c = map(np.asarray, (a, b, c)); p, q = b+(a-b)*soft, b+(c-b)*soft
    u = np.linspace(0, 1, 12)[:, None]
    return np.vstack([a, p, (1-u)**2*p+2*u*(1-u)*b+u*u*q, q, c])

def part(path, t0, t1):
    """piece of a path between two arc-length fractions"""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s = np.linspace(t0*d[-1], t1*d[-1], 24)
    return np.stack([np.interp(s, d, path[:, 0]), np.interp(s, d, path[:, 1])], 1)

def ribbon(path, w0, w1):
    """garment tube with flat (cut cloth) ends, tapering from width w0 to w1"""
    d = np.gradient(path, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]+1e-9; n = np.stack([-d[:, 1], d[:, 0]], 1)
    w = np.linspace(w0, w1, len(path))[:, None]/2
    return np.vstack([path+n*w, (path-n*w)[::-1]])

def union(c, shapes, fill, ol=OL):
    """several shapes drawn as ONE piece of cloth: a single outline, no inner seams"""
    m = np.zeros(c.a.shape[:2], np.uint8)
    for sh in shapes: cv2.fillPoly(m, [c.px(sh)], 255, cv2.LINE_8, 4)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(c.a, cnt, -1, fill, -1, cv2.LINE_AA)
    if ol: cv2.drawContours(c.a, cnt, -1, INK, c.t(ol), cv2.LINE_AA)

def place(pts, at, ang, flip=1):
    return np.asarray(at)+(np.asarray(pts, float)*[flip, 1]) @ P.rot(ang).T

def smooth(pts, n=3):
    p = np.asarray(pts, float)
    for _ in range(n): p = np.stack([0.75*p+0.25*np.roll(p, -1, 0), 0.25*p+0.75*np.roll(p, -1, 0)], 1).reshape(-1, 2)
    return p

# local shapes (H): origin at the joint
GLOVE = smooth([(-.012, .006), (.012, .006), (.020, -.020), (.034, -.040), (.028, -.054), (.016, -.044), (.018, -.078), (.008, -.088), (.001, -.070), (-.004, -.092), (-.016, -.088), (-.017, -.068), (-.026, -.072), (-.028, -.040), (-.020, -.012)], 2)
FIST = smooth([(-.012, .006), (.012, .006), (.024, -.014), (.028, -.042), (.014, -.058), (-.014, -.058), (-.027, -.040), (-.022, -.012)], 2)
FRONT_SHOE = [(-.010, .014), (.012, .014), (.028, -.020), (.034, -.044), (.022, -.053), (-.024, -.053), (-.032, -.042), (-.022, -.018)]
FRONT_SHOE = [(x*1.15, y*1.34) for x, y in FRONT_SHOE]

def torso_points(O, part_, grow=1.0, extra=0.0):
    rows = [r for r in silhouette(O['view']) if (r[0] >= .062 if part_ == 'top' else r[0] <= .066)]
    right = [(max(x1, .0)*grow+extra, h) for h, x0, x1 in rows]; left = [(min(x0, .0)*grow-extra, h) for h, x0, x1 in rows]
    if part_ == 'top': right = [(.035, NECK_UP+.006)]+right; left = [(-.035, NECK_UP+.006)]+left
    return place(right+left[::-1], O['pelvis'], O['torso'])

def shoe(c, O, t, style, col):
    ang = O['foot_'+t]; a = O['ankle_'+t]
    pts = P.SHOE if O['view'] == 'side' else FRONT_SHOE
    q = lambda p: place(p, a, ang)
    if style == 'bare': c.poly(q(smooth(pts, 1)), SKIN); return
    if style == 'sandal':
        c.poly(q(smooth(pts, 1)), SKIN)
        x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
        c.poly(q([(x0, -.040), (x1, -.040), (x1-.004, -.053), (x0+.004, -.053)]), col)
        c.line(q([(x0*.3, -.040), (x1*.35, -.014), (x1*.75, -.040)]), col, .011); return
    c.poly(q(smooth(pts, 1)), col)
    if style == 'boot':
        c.poly(q([(-.022, .040), (.018, .040), (.020, -.010), (-.024, -.012)]), col)
    x0, x1 = min(p[0] for p in pts)*.92, max(p[0] for p in pts)*.95
    c.poly(q([(x0, -.040), (x1, -.040), (x1-.006, -.052), (x0+.006, -.052)]), (245, 245, 245) if style == 'sneaker' else dk(col, .6), OL*.6)
    if style == 'sneaker':
        for dy in (-.004, -.016): c.line(q([(-.008, dy), (.014, dy-.002)]), (250, 250, 250), .0045)

def arm(c, O, t, f, hold=True):
    start = O['shoulder_'+t]
    if O['view'] != 'side':                       # the arm starts inside the torso, so no cap shows above the shoulder
        start = start+np.array([(O['pelvis'][0]-start[0])*0.12, -0.022])
    path = limb(start, O['elbow_'+t], O['wrist_'+t])
    col = rgb(f['sleeve_color'] if 'sleeve_color' in f else f.get('coat', f['top']))
    s = f.get('sleeve', 0.0)
    c.tube(path, W_ARM, SKIN)
    if s:
        w = W_ARM*(1.55 if f.get('puffy') else 1.18)
        seg = part(path, 0, s if s < 1 else 0.96)
        c.ball(path[0], w*.5, col)
        c.poly(ribbon(seg, w, w*(.95 if s == 1 else 1.12)), col)
        c.ball(path[0], w*.5-OL*.6, col, 0)
        if f.get('stripes'):
            for u in (.2, .4, .6, .8): c.poly(ribbon(part(seg, u-.045, u+.045), w-OL*1.5, w-OL*1.5), rgb(f['stripes']), 0)
        if f.get('trim'): c.poly(ribbon(part(seg, .86, .96), w*1.1, w*1.1), rgb(f['trim']), 0)
    else: c.ball(path[0], W_ARM*.5, rgb(f['top']), 0)
    ang = O.get('hand_'+t)
    if ang is None:
        v = O['wrist_'+t]-O['elbow_'+t]; ang = math.degrees(math.atan2(v[0], -v[1]))
    if hold and t == 'a' and f.get('hold'): accessory(c, O, f['hold'], O['wrist_'+t])
    shape = FIST if (f.get('fist') or (hold and t == 'a' and f.get('hold'))) else GLOVE
    c.poly(place(shape*1.05, O['wrist_'+t], ang, -O['sign_'+t]), HAND)

def accessory(c, O, kind, w):
    brown, steel = (150, 96, 48), (140, 144, 150)
    if kind == 'bag':
        c.ball(w+V(0, -.085), .052, (166, 112, 60)); c.poly(place([(-.02, .0), (.02, .0), (.012, -.04), (-.012, -.04)], w+V(0, -.008), 0), (166, 112, 60))
        c.line([w+V(.0, -.062), w+V(.0, -.11)], INK, .006)
        c.line([w+V(.012, -.072), w+V(-.012, -.078), w+V(.012, -.094), w+V(-.012, -.10)], INK, .006)
    elif kind == 'axe':
        a, b = w+V(.035, .03), w+V(-.07, -.11); c.tube([a, b], .012, brown)
        c.poly(place([(-.04, .012), (.012, .016), (.016, -.012), (-.006, -.034), (-.046, -.020)], b, 0), steel)
    elif kind == 'staff':
        a, b = V(w[0], w[1]+.07), V(w[0]+.012, max(0.004, w[1]-.34)); c.tube([a, b], .014, brown); c.ball(a, .013, brown)

def legs_cloth(c, O, t, f):
    path = limb(O['hip_'+t], O['knee_'+t], O['ankle_'+t])
    c.tube(path, W_LEG, SKIN)

def bottoms(c, O, f):
    col = f.get('pants') or f.get('shorts')
    if not col: c.poly(torso_points(O, 'hips', 1.03), rgb(f['top'])); return
    segs = [part(limb(O['hip_'+t], O['knee_'+t], O['ankle_'+t]), 0, .93 if f.get('pants') else .40) for t in 'ab']
    w0, w1 = (W_LEG*1.30, W_LEG*.98) if f.get('pants') else (W_LEG*1.34, W_LEG*1.38)
    union(c, [torso_points(O, 'hips', 1.03)]+[ribbon(g, w0, w1) for g in segs], rgb(col))
    for g in segs:
        if f.get('trim'): c.poly(ribbon(part(g, .84, .95), w1-OL*1.5, w1-OL*1.5), rgb(f['trim']), 0)

def long_garment(c, O, col, hem_frac, pad, open_front=False, shirt=None):
    """thobe / coat: shoulders down to a hem that follows both legs"""
    up = up_of(O)
    legs = []
    for t in 'ab':
        path = limb(O['hip_'+t], O['knee_'+t], O['ankle_'+t]); legs.append(part(path, 0, hem_frac))
    top = torso_points(O, 'top', 1.04, .004)
    hem = np.array([l[-1] for l in legs]); knees = np.array([l[12] for l in legs])
    cloud = np.vstack([torso_points(O, 'hips', 1.06, .004), up([(-.05, .09), (.05, .09)]),
                       knees+[pad*.85, 0], knees-[pad*.85, 0], hem+[pad, 0], hem-[pad, 0]])
    hull = cv2.convexHull(cloud.astype(np.float32)).reshape(-1, 2)
    union(c, [hull, top], col)
    mid = (hem[0]+hem[1])/2
    if open_front:
        if O['view'] == 'front':
            c.poly(np.vstack([up([(-.022, .322), (.022, .322), (.012, .06)]), [mid+[.018, 0], mid-[.018, 0]], up([(-.012, .06)])]), shirt, OL*.8)
    else:
        c.line(np.vstack([up([(0, .30), (0, .20)])]), dk(col), .004)
        for y in (.29, .26, .23): c.ball(up([(0, y)])[0], .004, dk(col, .7), 0)
    c.line([hull[:, 0].mean()*V(1, 0)+V(0, up([(0, 0)])[0][1]), mid], dk(col, .9), .003)

def body_clothes(c, O, f):
    up = up_of(O); view = O['view']
    fx = .036 if view == 'side' else 0.0          # where the chest front is
    top = rgb(f['top']); grow = 1.14 if f.get('puffy') else 1.05 if f is not OUTFITS['base'] else 1.0
    if f.get('robe'):
        long_garment(c, O, rgb(f['robe']), .90, .060); return
    bottoms(c, O, f)
    c.poly(torso_points(O, 'top', grow), top)
    if f.get('stripes'):
        for y in (.11, .16, .21, .26):
            w = .046+(y-.11)*.09
            c.poly(up([(-w, y), (w, y), (w, y+.022), (-w, y+.022)]), rgb(f['stripes']), 0)
    if f.get('puffy'):
        for y in (.12, .18, .24): c.line(up([(-.062, y), (0, y-.006), (.062, y)]), dk(top, .7), .004)
    if view != 'back':
        if f.get('shirt_front'):
            c.poly(up([(fx-.024, .324), (fx+.024, .324), (fx, .19)]), rgb(f['shirt_front']), OL*.8)
        if f.get('tie'):
            c.poly(up([(fx-.010, .312), (fx+.010, .312), (fx+.014, .15), (fx, .125), (fx-.014, .15)]), rgb(f['tie']), OL*.7)
        e = f.get('emblem'); ex = fx
        if e == 'ball':
            c.ball(up([(ex, .23)])[0], .030, top, 0); ctr = up([(ex, .23)])[0]
            for r in (np.linspace(0, 2*math.pi, 30),): c.line(ctr+np.stack([np.cos(r), np.sin(r)], 1)*.030, (255, 255, 255), .004)
            c.line([ctr+V(-.03, 0), ctr+V(.03, 0)], (255, 255, 255), .004); c.line([ctr+V(0, -.03), ctr+V(0, .03)], (255, 255, 255), .004)
        if e == 'bolt': c.poly(up([(ex-.028, .268), (ex+.030, .268), (ex+.008, .246), (ex+.020, .246), (ex-.008, .195), (ex-.002, .232), (ex-.014, .232)]), (242, 196, 44), OL*.6)
        if e == 'badge':
            c.poly(up([(.020, .262), (.044, .268), (.042, .240), (.032, .228), (.022, .240)]), (232, 186, 52), OL*.6)
            for x in (-.03, .03): c.poly(up([(x-.014, .225), (x+.014, .225), (x+.014, .195), (x-.014, .195)]), dk(top, .9), OL*.5)
    if f.get('belt'): c.poly(up([(-.052, .075), (.052, .075), (.053, .052), (-.053, .052)]), rgb(f['belt']), OL*.7)
    if f.get('coat'): long_garment(c, O, rgb(f['coat']), .55, .052, True, top)
    if f.get('neckwear') == 'stethoscope' and view != 'back':
        c.line(up([(fx-.026, .322), (fx-.030, .24), (fx, .21), (fx+.030, .24), (fx+.026, .322)]), (60, 62, 70), .007)
        c.ball(up([(fx+.030, .19)])[0], .012, (170, 174, 182))
    if f.get('scarf'):
        col = rgb(f['scarf']); c.tube(up([(-.040, .336), (0, .318), (.040, .336)]), .030, col)
        if view != 'back': c.poly(up([(fx+.006, .322), (fx+.038, .322), (fx+.040, .19), (fx+.012, .19)]), col)

def backpack(c, O, f, layer):
    if f.get('back') != 'backpack': return
    up = up_of(O); col = (30, 52, 100)
    if layer == 'behind':
        if O['view'] == 'side': c.poly(smooth(up([(-.04, .31), (-.115, .28), (-.12, .12), (-.04, .09)]), 2), col)
        elif O['view'] == 'front': c.poly(smooth(up([(-.088, .31), (.088, .31), (.092, .11), (-.092, .11)]), 2), col)
    else:
        if O['view'] == 'back': c.poly(smooth(up([(-.062, .305), (.062, .305), (.068, .10), (-.068, .10)]), 2), col); c.line(up([(-.05, .17), (.05, .17)]), INK, .004)
        elif O['view'] == 'front':
            for x in (-.045, .045): c.tube(up([(x, .322), (x*1.15, .24), (x*1.3, .14)]), .014, col)
        else: c.tube(up([(-.02, .322), (.038, .26), (-.04, .15)]), .014, col)

def cape(c, O, f):
    if not f.get('cape'): return
    up = up_of(O); col = rgb(f['cape'])
    feet_y = min(O['ankle_a'][1], O['ankle_b'][1])
    if O['view'] == 'side':
        flying = abs(O['torso']) > 45
        pts = up([(-.01, .322), (-.06, .29), (-.10, .10), (-.14, -.10), (-.10, -.18), (-.06, -.14), (-.035, .10)])
    else:
        pts = up([(-.055, .320), (.055, .320), (.115, .12), (.150, -.16), (.075, -.13), (0, -.17), (-.075, -.13), (-.150, -.16), (-.115, .12)])
    pts = pts.copy(); pts[:, 1] = np.maximum(pts[:, 1], 0.012)
    c.poly(smooth(pts, 1), col)

def head_item(c, O, f, mouth, neck):
    kw = {'mouth': mouth}
    if f.get('hat') in ('shemagh', 'turban'): kw['headwear'] = f['hat']       # layers already fitted to this head
    img, meta = headlib.compose(O['view'], **kw)
    pivot, k = meta['neck'], c.h/meta['pixels_per_H']; a = math.radians(O['head'])
    A = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])*k
    Mx = np.hstack([A, (c.o+neck*[c.h, -c.h]-A @ np.array(pivot, float))[:, None]])
    h, w = img.shape[:2]; cor = (A @ np.array([[0, w, w, 0], [0, 0, h, h]], float)).T+Mx[:, 2]
    x0, y0 = np.maximum(np.floor(cor.min(0)).astype(int)-1, 0); x1, y1 = np.minimum(np.ceil(cor.max(0)).astype(int)+1, [c.a.shape[1], c.a.shape[0]])
    Mx[:, 2] -= (x0, y0); wp = cv2.warpAffine(img, Mx, (int(x1-x0), int(y1-y0)), flags=cv2.INTER_LINEAR)
    roi = c.a[y0:y1, x0:x1]; roi[:] = np.clip(wp[..., :3]+roi*(1-wp[..., 3:4]/255.0), 0, 255).astype(np.uint8)

def headwear(c, O, f, chin):
    view = O['view']; side = view == 'side'
    cx = -.014 if side else 0.0
    q = lambda p: place(p, chin, O['head'])
    S_ = lambda pts, sx, sy: q([(x*sx+cx, y*sy) for x, y in pts])
    S = lambda pts: S_(pts, 1.70, 1.34)          # hats
    if f.get('hat') == 'ghutra': S = lambda pts: S_(pts, 1.36, 1.34)     # cloth hangs close to the box
    F = lambda pts: S_(pts, 1.50, 0.98)          # things on the face
    kind = f.get('hat'); face = f.get('face')
    if face == 'mask' and view != 'back':
        if side:
            c.poly(F(smooth([(-.02, .135), (.105, .150), (.112, .100), (.040, .095)], 2)), (28, 26, 30))
            c.ball(F([(.083, .120)])[0], .014, (250, 250, 250)); c.ball(F([(.087, .118)])[0], .007, INK, 0)
        else:
            c.poly(F(smooth([(-.105, .150), (-.040, .160), (0, .136), (.040, .160), (.105, .150), (.092, .093), (.035, .088), (0, .108), (-.035, .088), (-.092, .093)], 2)), (28, 26, 30))
            for x in (-.038, .040):
                c.ball(F([(x, .121)])[0], .022, (250, 250, 250)); c.ball(F([(x+.004, .118)])[0], .010, INK, 0)
    if face == 'mustache' and view != 'back':
        x = .085 if side else .004
        c.poly(F(smooth([(x, .068), (x+.025, .072), (x+.052, .048), (x+.020, .052), (x, .058), (x-.020, .052), (x-.052, .048), (x-.025, .072)] if not side else
                        [(x, .068), (x+.030, .066), (x+.024, .052), (x-.014, .044), (x-.012, .060)], 2)), INK)
    if not kind or kind in ('shemagh', 'turban'): return
    if kind in ('ghutra', 'shemagh'):
        base = (250, 250, 250) if kind == 'ghutra' else (244, 240, 240)
        if view == 'front':
            shapes = [[(s*x, y) for x, y in ((.128, .262), (.094, .268), (.092, .06), (.030, -.040), (.095, -.085), (.170, -.050), (.150, .10))] for s in (-1, 1)]+[
                      [(-.132, .225), (-.105, .292), (0, .315), (.105, .292), (.132, .225), (.06, .245), (0, .232), (-.06, .245)]]
        elif view == 'back':
            shapes = [[(-.135, .22), (-.105, .295), (0, .315), (.105, .295), (.135, .22), (.155, -.04), (.07, -.06), (0, -.085), (-.07, -.06), (-.155, -.04)]]
        else:
            shapes = [[(-.14, .22), (-.11, .295), (0, .315), (.09, .295), (.125, .235), (.03, .235), (-.015, .17), (-.005, .02), (.02, -.05), (-.10, -.06), (-.16, -.03), (-.13, .09)]]
        for sh in shapes:
            pts = S(sh); c.poly(pts, base)
            if len(sh) == 7 and view == 'front':
                sx = 1 if sh[0][0] > 0 else -1; c.line(S([(sx*.122, .20), (sx*.135, .06), (sx*.125, -.05)]), (205, 205, 210), .004)
            if kind == 'shemagh':
                mask = np.zeros(c.a.shape[:2], np.uint8); cv2.fillPoly(mask, [c.px(pts)], 255, cv2.LINE_8, 4)
                mask = cv2.erode(mask, np.ones((c.t(.004)*2+1,)*2, np.uint8))
                yy, xx = np.indices(mask.shape); step = max(4, c.t(.017)); grid = (((xx+yy) % step) < step//3) | (((xx-yy) % step) < step//3)
                c.a[(mask > 0) & grid] = (196, 34, 44)
        x0, x1 = (-.122, .110) if side else (-.122, .122)
        for y in (.252, .278): c.tube(S([(x0, y-.006), ((x0+x1)/2, y+.004), (x1, y-.006)]), .016, (26, 24, 28))
    elif kind in ('beanie', 'thief'):
        col = (28, 44, 84) if kind == 'beanie' else (40, 40, 46)
        c.poly(S(smooth([(-.128, .205), (-.118, .285), (-.06, .335), (.02, .342), (.09, .318), (.124, .262), (.124, .205)], 2)), col)
        c.poly(S([(-.134, .232), (.130, .232), (.130, .188), (-.134, .188)]), dk(col, .85))
        for x in np.linspace(-.11, .11, 9): c.line(S([(x, .192), (x, .228)]), dk(col, .6), .0035)
        if kind == 'beanie': c.ball(S([(0, .356)])[0], .030, (246, 246, 246))
    elif kind == 'police':
        col = (24, 36, 74)
        c.poly(S([(-.150, .300), (-.090, .338), (0, .352), (.090, .338), (.150, .300), (.112, .246), (-.112, .246)]), col)
        c.poly(S([(-.115, .250), (.115, .250), (.112, .212), (-.112, .212)]), col)
        brim = [(.08, .215), (.165, .200), (.155, .184), (.07, .196)] if side else [(-.112, .212), (.112, .212), (.092, .186), (0, .176), (-.092, .186)]
        if view != 'back': c.poly(S(brim), (22, 22, 26))
        if view != 'back':
            bx = .085 if side else 0
            c.poly(S([(bx-.022, .318), (bx+.022, .318), (bx+.018, .274), (bx, .262), (bx-.018, .274)]), (232, 186, 52))
    elif kind == 'turban':
        white, sh = (250, 250, 248), (206, 206, 208)
        if view != 'back':
            flaps = [[(-.13, .22), (-.092, .22), (-.096, -.02), (-.155, -.05)]] if side else [[(s*.130, .225), (s*.094, .225), (s*.092, .0), (s*.060, -.055), (s*.165, -.045)] for s in (-1, 1)]
            for fl in flaps: c.poly(S(fl), white)
        else: c.poly(S([(-.13, .23), (.13, .23), (.14, -.02), (-.14, -.02)]), white)
        c.poly(S(smooth([(-.140, .215), (-.150, .272), (-.110, .335), (-.020, .362), (.085, .348), (.145, .292), (.138, .222), (.06, .238), (-.05, .230)], 2)), white)
        for a, b, d in (((-.14, .245), (-.01, .285), (.09, .345)), ((-.11, .320), (.01, .318), (.135, .255)), ((-.06, .235), (.05, .262), (.14, .250))):
            c.line(S([a, b, d]), sh, .0045)

def character(img, O, outfit='base', origin=(960, 960), hpx=720, mouth='closed', props=None, sockets=None):
    """draw the character on an RGB uint8 image (already supersampled by the caller if wanted)"""
    c = Canvas(img, np.array(origin, float), hpx); f = OUTFITS[outfit] if isinstance(outfit, str) else outfit
    view = O['view']
    up = P.rot(O['torso']) @ np.array([0.0, 1.0]); collar = O['pelvis']+up*P.NECK_UP
    chin = collar+P.rot(O['head']) @ np.array([0.0, CHIN])
    def attach(layer):
        for name, (pim, pivot) in (props or {}).items():
            so = sockets[name]
            if so['layer'][view] != layer: continue
            joint = {'head': collar, 'back': collar, 'hand_r': O['wrist_a'], 'hand_l': O['wrist_b']}[name]
            at = c.o+joint*[c.h, -c.h]+np.array(so['offset'])*c.h; x, y = (at-pivot).astype(int)
            roi = c.a[y:y+pim.shape[0], x:x+pim.shape[1]]; al = pim[..., 3:4]/255.0; roi[:] = (pim[..., :3]*al+roi*(1-al)).astype(np.uint8)
    attach('behind')
    if view != 'back': cape(c, O, f)
    backpack(c, O, f, 'behind')
    order = sorted('ab', key=lambda t: O['depth_'+t])
    far, near = order
    if view == 'side': arm(c, O, 'b', f, False)
    for t in (far, near):
        shoe_ = None; legs_cloth(c, O, t, f); shoe(c, O, t, f['shoes'][0], rgb(f['shoes'][1]) if len(f['shoes']) > 1 else SKIN)
    c.tube([collar-up*.012, chin+(chin-collar)*.9], W_NECK, SKIN)
    body_clothes(c, O, f)
    backpack(c, O, f, 'front')
    if view == 'side': arm(c, O, 'a', f)
    else:
        arm(c, O, 'a', f); arm(c, O, 'b', f)
    if view == 'back': cape(c, O, f)
    head_item(c, O, f, mouth, collar)
    headwear(c, O, f, chin)
    attach('front')
    return img


def pose_front(mot, view, p):
    J, info = solve.pose(mot, view, p); rs = solve.RIGHT_SIGN[view]
    spine = J['neck'][:2]-J['pelvis'][:2]
    O = {'view': view, 'pelvis': J['pelvis'][:2], 'torso': math.degrees(math.atan2(-spine[0], spine[1])),
         'head': info['roll']+(info['head_tilt'] if info['free'] else 0.0)}
    for s_, t, sign in (('r', 'a', rs), ('l', 'b', -rs)):
        for n in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'): O[n+'_'+t] = J[n+'_'+s_][:2]
        O['sign_'+t] = sign; O['foot_'+t] = info['tilt']; O['depth_'+t] = float(J['ankle_'+s_][2])*(1 if view == 'front' else -1)
    return O

_body = None
def pose_side(mot, p):
    global _body
    if _body is None: _body = side.build()[1]
    T = side.transforms(_body, side.channels(mot, p, _body), mot.get('side', {}).get('level_soles', False))
    pt = lambda n: np.array([T[n][1][0], -T[n][1][1]], float)/walk.WORLD_H
    O = {'view': 'side', 'pelvis': pt('torso'), 'torso': T['torso'][2], 'head': T['head'][2]}
    for s_, t in (('n', 'a'), ('f', 'b')):
        for n, piece in (('shoulder', 'upper_arm'), ('elbow', 'forearm'), ('wrist', 'hand'), ('hip', 'thigh'), ('knee', 'shin'), ('ankle', 'foot')):
            O[n+'_'+t] = pt(piece+'_'+s_)
        O['foot_'+t] = T['foot_'+s_][2]; O['sign_'+t] = 1; O['depth_'+t] = 1 if s_ == 'n' else -1
    if mot.get('ground', True):                      # the drawn shoe, not the sprite, has to touch the ground
        d = np.array([0.0, -min(O['ankle_'+t][1]+P.shoe_low(O['foot_'+t]) for t in 'ab')])
        O = {k: (v+d if isinstance(v, np.ndarray) else v) for k, v in O.items()}
    return O

def pose_at(mot, view, p): return pose_side(mot, p) if view == 'side' else pose_front(mot, view, p)
