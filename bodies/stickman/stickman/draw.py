"""The skin and the clothes: everything is drawn as continuous outlined shapes over the joints, so no joint seams or rings."""
import math, json, os, numpy as np, cv2
from . import head as headlib, pose as P
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = P.SPEC; SKIN = tuple(SPEC['skin']['color']); SHADE = tuple(SPEC['skin']['shade']); INK = (20, 16, 18)
W_ARM, W_LEG, W_NECK, OL = (SPEC['skin'][k] for k in ('arm_width', 'leg_width', 'neck_width', 'outline'))
OUTFITS = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits.json')))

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
TORSO_F = [(0, .330), (.022, .329), (.058, .317), (.068, .296), (.062, .24), (.052, .16), (.049, .09), (.053, .064)]
HIPS_F = [(.054, .066), (.066, .020), (.064, -.022), (.054, -.032)]
TORSO_S = ([(.020, .328), (.046, .292), (.056, .23), (.046, .16), (.046, .08), (.050, .062)], [(-.040, .062), (-.036, .09), (-.044, .16), (-.055, .24), (-.046, .298), (-.014, .328)])
HIPS_S = ([(.051, .064), (.054, .02), (.042, -.028)], [(-.030, -.034), (-.056, .000), (-.050, .045), (-.040, .064)])

def torso_local(O, part_, grow=1.0, extra=0.0):
    if O['view'] == 'side':
        f, b = TORSO_S if part_ == 'top' else HIPS_S
        return [(x*grow+extra*np.sign(x), y) for x, y in f+b]
    h = TORSO_F if part_ == 'top' else HIPS_F
    right = [(x*grow+(extra if x else 0), y) for x, y in h]
    return right+[(-x, y) for x, y in right[::-1]]

def torso_points(O, part_, grow=1.0, extra=0.0):
    return place(torso_local(O, part_, grow, extra), O['pelvis'], O['torso'])

def star_shape(cx, cy, r, rot=0.0, inner=0.44):
    a = np.linspace(-math.pi/2+rot, 3*math.pi/2+rot, 11)[:-1]
    rr = np.where(np.arange(10) % 2 == 0, r, r*inner)
    return np.stack([cx+np.cos(a)*rr, cy+np.sin(a)*rr], 1)

def inside(poly, p):
    cnt = (np.asarray(poly, float)*1000).astype(np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(cnt, (float(p[0])*1000, float(p[1])*1000), False) >= 0

def scatter_stars(c, to_screen, polys, col, n=26, seed=5, r=0.017):
    """small stars scattered inside the garment polygons, in the polygon's own frame"""
    rng = np.random.default_rng(seed)
    pts = np.vstack([np.asarray(p, float) for p in polys])
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    placed = tries = 0
    while placed < n and tries < n*60:
        tries += 1
        p = (rng.uniform(x0, x1), rng.uniform(y0, y1))
        if any(inside(poly, p) for poly in polys):
            c.poly(to_screen(star_shape(p[0], p[1], r*rng.uniform(.72, 1.2), rng.uniform(0, 1.3))), col, 0)
            placed += 1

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
    path = limb(O['shoulder_'+t], O['elbow_'+t], O['wrist_'+t])
    col = rgb(f['sleeve_color'] if 'sleeve_color' in f else f.get('coat', f['top']))
    s = f.get('sleeve', 0.0)
    c.tube(path, W_ARM, SKIN)
    if s:
        w = W_ARM*(2.9 if f.get('puffy') else 1.75)
        seg = part(path, 0, s if s < 1 else 0.96)
        c.ball(path[0], w*.5, col)
        c.poly(ribbon(seg, w, w*(.95 if s == 1 else 1.12)), col)
        c.ball(path[0], w*.5-OL*.6, col, 0)
        if f.get('stripes'):
            for u in (.2, .4, .6, .8): c.poly(ribbon(part(seg, u-.045, u+.045), w-OL*1.5, w-OL*1.5), rgb(f['stripes']), 0)
        if f.get('trim'): c.poly(ribbon(part(seg, .86, .96), w*1.1, w*1.1), rgb(f['trim']), 0)
        if f.get('stars'):
            scatter_stars(c, lambda p: p, [ribbon(seg, w*.92, w*.92)], rgb(f['stars']), n=4, seed=11+int(w*1000), r=0.012)
    else: c.ball(path[0], W_ARM*.62, rgb(f['top']), 0)
    ang = O.get('hand_'+t)
    if ang is None:
        v = O['wrist_'+t]-O['elbow_'+t]; ang = math.degrees(math.atan2(v[0], -v[1]))
    if hold and t == 'a' and f.get('hold'): accessory(c, O, f['hold'], O['wrist_'+t])
    shape = FIST if (f.get('fist') or (hold and t == 'a' and f.get('hold'))) else GLOVE
    c.poly(place(shape*1.1, O['wrist_'+t], ang, -O['sign_'+t]), SKIN)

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
    w0, w1 = (W_LEG*2.7, W_LEG*1.9) if f.get('pants') else (W_LEG*2.8, W_LEG*2.9)
    shapes = [torso_points(O, 'hips', 1.03)]+[ribbon(g, w0, w1) for g in segs]
    union(c, shapes, rgb(col))
    if f.get('stars'):
        scatter_stars(c, lambda p: p, [ribbon(g, w0*.9, w1*.9) for g in segs], rgb(f['stars']), n=10, seed=23, r=0.014)
    for g in segs:
        if f.get('trim'): c.poly(ribbon(part(g, .84, .95), w1-OL*1.5, w1-OL*1.5), rgb(f['trim']), 0)

def long_garment(c, O, col, hem_frac, pad, open_front=False, shirt=None):
    """thobe / coat: shoulders down to a hem that follows both legs"""
    up = lambda p: place(p, O['pelvis'], O['torso'])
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
    up = lambda p: place(p, O['pelvis'], O['torso']); view = O['view']
    fx = .032 if view == 'side' else 0.0          # where the chest front is
    top = rgb(f['top']); grow = 1.14 if f.get('puffy') else 1.05 if f is not OUTFITS['base'] else 1.0
    if f.get('robe'):
        long_garment(c, O, rgb(f['robe']), .90, .034); return
    bottoms(c, O, f)
    tloc = torso_local(O, 'top', grow)
    c.poly(place(tloc, O['pelvis'], O['torso']), top)
    if f.get('stars'):
        scatter_stars(c, up, [tloc], rgb(f['stars']), n=f.get('star_n', 24), seed=f.get('star_seed', 5))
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
    if f.get('coat'): long_garment(c, O, rgb(f['coat']), .55, .030, True, top)
    if f.get('neckwear') == 'stethoscope' and view != 'back':
        c.line(up([(fx-.026, .322), (fx-.030, .24), (fx, .21), (fx+.030, .24), (fx+.026, .322)]), (60, 62, 70), .007)
        c.ball(up([(fx+.030, .19)])[0], .012, (170, 174, 182))
    if f.get('scarf'):
        col = rgb(f['scarf']); c.tube(up([(-.040, .336), (0, .318), (.040, .336)]), .030, col)
        if view != 'back': c.poly(up([(fx+.006, .322), (fx+.038, .322), (fx+.040, .19), (fx+.012, .19)]), col)

def backpack(c, O, f, layer):
    if f.get('back') != 'backpack': return
    up = lambda p: place(p, O['pelvis'], O['torso']); col = (30, 52, 100)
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
    up = lambda p: place(p, O['pelvis'], O['torso']); col = rgb(f['cape'])
    feet_y = min(O['ankle_a'][1], O['ankle_b'][1])
    if O['view'] == 'side':
        flying = abs(O['torso']) > 45
        pts = up([(-.01, .322), (-.06, .29), (-.10, .10), (-.14, -.10), (-.10, -.18), (-.06, -.14), (-.035, .10)])
    else:
        pts = up([(-.055, .320), (.055, .320), (.115, .12), (.150, -.16), (.075, -.13), (0, -.17), (-.075, -.13), (-.150, -.16), (-.115, .12)])
    pts = pts.copy(); pts[:, 1] = np.maximum(pts[:, 1], 0.012)
    c.poly(smooth(pts, 1), col)

COVERING_HATS = ('beanie', 'thief', 'police', 'turban')


def head_item(c, O, f, mouth, neck_top, face=None):
    ang = O['head']; view = O['view']
    g = headlib.geom(view)
    O['head_top'], O['skull_top'], O['head_half_w'] = g['top'], g['skull'], g['half_w']
    img, pivot, hp = headlib.compose2(view, mouth, hair=True, **(face or {}))
    O['hat'] = None
    if headlib.HAT and f.get('hat') in ('beanie', 'thief'):
        # a hat hugs the skull: the cuff sits on the brow, the crown just above the head, and the
        # hair above the cuff is hidden under it instead of flaring out through the dome
        g2 = headlib.geom(view)
        brow = max(g2.get('brow') or 0, g2['eye']) + .008
        cuff_top = brow + .046
        yrow = int(round(pivot[1] - cuff_top * hp))
        al = img[..., 3] > 40
        row = np.nonzero(al[yrow])[0] if 0 <= yrow < al.shape[0] else []
        ybrow = int(round(pivot[1] - brow * hp))
        rowb = np.nonzero(al[ybrow])[0] if 0 <= ybrow < al.shape[0] else []
        wc = (max(abs(rowb.min() - pivot[0]), abs(rowb.max() - pivot[0])) / hp if len(rowb)
              else g2['half_w']) * 1.01                       # the brim follows the head at the brow
        # over bare skin the dome hugs the skull; over a hair mass it follows the head's own outline
        if g2.get('hat_w'):
            w = wc = g2['hat_w']
        else:
            w = wc if g2.get('over_hair') else g2['face_half'] * 1.05
        hx = g2.get('hat_cx') or 0.0
        if yrow > 0:
            # hide only the hair the hat actually covers: what is above the brim's bottom edge and
            # inside the hat's own width. Hair outside it keeps its own outline.
            cols = np.abs(np.arange(img.shape[1]) - pivot[0] - hx * hp) <= wc * hp
            if view == 'side':
                # in profile the hair sweeps back past the hat: keep the sweep behind it, take the
                # hair over the forehead off like the front view does
                xcut = int(round(pivot[0] + hx * hp - wc * hp))
                img[:ybrow + 1, max(0, xcut):, 3] = 0
            else:
                img[:ybrow + 1, :, 3] = 0             # front and back: nothing of the hair above the brim
        O['hat'] = dict(brow=brow, cuff_top=cuff_top, crown=g2['top'] + .004, w=w, wc=wc, cx=hx)
    k = c.h/hp; a = math.radians(ang)
    A = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])*k      # CCW on screen
    target = c.o+neck_top*[c.h, -c.h]
    Mx = np.hstack([A, (target-A @ np.array(pivot, float))[:, None]])
    h, w = img.shape[:2]; corners = (Mx[:, :2] @ np.array([[0, w, w, 0], [0, 0, h, h]], float)).T+Mx[:, 2]
    CH, CW = c.a.shape[:2]
    x0, y0 = np.maximum(np.floor(corners.min(0)).astype(int)-1, 0)
    x1, y1 = np.minimum(np.ceil(corners.max(0)).astype(int)+1, [CW, CH])
    x0, y0 = int(min(x0, CW-1)), int(min(y0, CH-1)); x1, y1 = int(max(x1, x0+1)), int(max(y1, y0+1))
    pre = img.copy(); pre[..., :3] *= pre[..., 3:4]/255.0
    if k < 0.75: pre = cv2.GaussianBlur(pre, (0, 0), 0.45/k)
    Mx[:, 2] -= (x0, y0); wp = cv2.warpAffine(pre, Mx, (int(x1-x0), int(y1-y0)), flags=cv2.INTER_LINEAR)
    roi = c.a[y0:y1, x0:x1]; roi[:] = np.clip(wp[..., :3]+roi*(1-wp[..., 3:4]/255.0), 0, 255).astype(np.uint8)

def long_hair(c, O, f, chin, front=False):
    """The mass that hangs past the chin. It has to be drawn outside the head layer:
    the layer ends at the chin, and this hair falls behind the shoulders."""
    if not f.get('hair'): return
    col = rgb(f['hair']); L = f.get('hair_len', .30); side = O['view'] == 'side'
    q = lambda pts: place(smooth(pts, 2), chin, O['head'])
    if front:
        # a lock falling over the near shoulder, in front of the body
        if side:
            c.poly(q([(-.020, -.02), (.030, -.05), (.020, -L*.55), (-.030, -L*.62)]), col)
        return
    if side:
        c.poly(q([(-.030, -.01), (-.120, -.02), (-.150, -.10), (-.170, -L*.55),
                  (-.150, -L), (-.100, -L-.035), (-.055, -L+.02), (-.020, -L-.02), (-.020, -.10)]), col)
        for u in (.35, .62, .85):
            c.line(q([(-.05, -.06), (-.10-u*.02, -.2-u*.3), (-.12, -u*L)]), dk(col, .78), .004)
    else:
        for sgn in (-1, 1):
            c.poly(q([(sgn*.020, .16), (sgn*.100, .12), (sgn*.118, -.02), (sgn*.126, -L*.6),
                      (sgn*.110, -L), (sgn*.070, -L-.03), (sgn*.030, -L+.02), (sgn*.018, -.10)]), col)


def headwear(c, O, f, chin):
    view = O['view']; side = view == 'side'
    q = lambda p: place(p, chin, O['head'])
    cx = -.006 if side else 0.0
    S = lambda pts: q([(x+cx, y) for x, y in pts])
    kind = f.get('hat') if headlib.HAT else None; face = f.get('face')
    if face == 'mask' and view != 'back':
        if side:
            c.poly(S(smooth([(-.02, .135), (.105, .150), (.112, .100), (.040, .095)], 2)), (28, 26, 30))
            c.ball(S([(.083, .120)])[0], .014, (250, 250, 250)); c.ball(S([(.087, .118)])[0], .007, INK, 0)
        else:
            c.poly(S(smooth([(-.105, .150), (-.040, .160), (0, .136), (.040, .160), (.105, .150), (.092, .093), (.035, .088), (0, .108), (-.035, .088), (-.092, .093)], 2)), (28, 26, 30))
            for x in (-.038, .040):
                c.ball(S([(x, .121)])[0], .022, (250, 250, 250)); c.ball(S([(x+.004, .118)])[0], .010, INK, 0)
    if face == 'mustache' and view != 'back':
        x = .085 if side else .004
        c.poly(S(smooth([(x, .068), (x+.025, .072), (x+.052, .048), (x+.020, .052), (x, .058), (x-.020, .052), (x-.052, .048), (x-.025, .072)] if not side else
                        [(x, .068), (x+.030, .066), (x+.024, .052), (x-.014, .044), (x-.012, .060)], 2)), INK)
    if not kind: return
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
        # fitted to the head it is on: the crown sits on the top of the art, the cuff on the brow,
        # and the bobble rests on the crown instead of floating above it
        col = (28, 44, 84) if kind == 'beanie' else (40, 40, 46)
        h = O.get('hat')
        if h:
            w, wc, crown, band_top, band_bot = h['w'], h['wc'], h['crown'], h['cuff_top'], h['brow']
        else:
            top = O.get('head_top', .298); hw = O.get('head_half_w', .136)
            crown = top + .004; band_top = crown - .075; band_bot = band_top - .046
            w = wc = hw * .90
        hx = (h or {}).get('cx', 0.0)
        if hx:
            S0 = S
            S = lambda pts: S0([(x + hx, y) for x, y in pts])
        arc = [(w * math.cos(a), band_top + (crown - band_top) * math.sin(a))
               for a in np.linspace(0.0, math.pi, 25)]
        c.poly(S(arc + [(-w, band_top), (w, band_top)]), col)          # the dome
        c.poly(S([(-wc, band_top + .004), (wc, band_top + .004),
                  (wc, band_bot), (-wc, band_bot)]), dk(col, .88))     # the rolled brim
        for x in np.linspace(-wc * .88, wc * .88, 9):
            c.line(S([(x, band_bot + .005), (x, band_top + .001)]), dk(col, .62), .0035)
        if kind == 'beanie': c.ball(S([(0, crown + .021)])[0], .026, (246, 246, 246))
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

def character(img, O, outfit='base', origin=(960, 960), hpx=720, mouth='closed', props=None, sockets=None, face=None):
    """draw the character on an RGB uint8 image (already supersampled by the caller if wanted)"""
    global SKIN, SHADE
    c = Canvas(img, np.array(origin, float), hpx); f = OUTFITS[outfit] if isinstance(outfit, str) else outfit
    if f.get('character'): headlib.load_character(f['character'])   # his own head set, from a file
    else: headlib.clear_character()                                 # no file: the outfit's own hat rule stands
    if f.get('skin'):
        SKIN = rgb(f['skin']); SHADE = rgb(f.get('skin_shade', f['skin']))
    else:
        SKIN = tuple(SPEC['skin']['color']); SHADE = tuple(SPEC['skin']['shade'])
    view = O['view']
    up = P.rot(O['torso']) @ np.array([0.0, 1.0]); collar = O['pelvis']+up*P.NECK_UP
    chin = collar+P.rot(O['head']) @ np.array([0.0, SPEC['chin_above_neck']])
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
        legs_cloth(c, O, t, f); shoe(c, O, t, f['shoes'][0], rgb(f['shoes'][1]) if len(f['shoes']) > 1 else SKIN)
    c.tube([collar-up*.012, chin+(chin-collar)*1.15], W_NECK, headlib.NECK or SKIN)
    body_clothes(c, O, f)
    long_hair(c, O, f, chin)
    backpack(c, O, f, 'front')
    if view == 'side': arm(c, O, 'a', f)
    else:
        arm(c, O, 'a', f); arm(c, O, 'b', f)
    if view == 'back': cape(c, O, f)
    head_item(c, O, f, mouth, chin, face)
    long_hair(c, O, f, chin, front=True)
    headwear(c, O, f, chin)
    attach('front')
    return img
