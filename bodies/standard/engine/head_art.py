"""Draws the head layers ONCE into assets/head/. Afterwards the engine only reads the PNGs + manifest.json, so any
layer is replaced by replacing its PNG (and pivot) with no code change.  `python -m engine.head_art` redraws all.

Coordinates: fractions of H, origin = NECK PIVOT (spec row 0.407, 'collar top'), y negative upwards.
spec.md: top of hair 0.407 above the neck, chin 0.009 below it, head incl. ears 0.463, face box 0.344, side depth .412."""
import os, sys, json, math, numpy as np, cv2
from PIL import Image, ImageDraw
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'master_body'))
from masterbody.kit import Cv, poly, chaikin, ORANGE, ORANGE_SH, BLACK, SS
from engine import from_drawing

OUT = os.path.join(ROOT, 'engine', 'assets', 'head')
HP = 1200
BOX = (-0.36, -0.54, 0.36, 0.14)
LIGHT, WHITE, RED, CREAM, CREAM_SH = (255, 196, 40), (238, 238, 240), (178, 30, 40), (236, 226, 200), (205, 192, 162)

# named attachment points of the base head, per view (the head's "joints")
EY, BY, NY, MY = -0.132, -0.192, -0.084, -0.033       # eyes, brows, nose, mouth rows (three-view drawing)
EX, SEX, SMX = 0.059, 0.106, 0.092                  # eye x in front; eye and mouth x in side
SLOTS = {
    'front': {'neck': (0, 0), 'crown': (0, -0.372), 'eyes': (0, EY), 'brows': (0, BY), 'mouth': (0, MY)},
    'back':  {'neck': (0, 0), 'crown': (0, -0.372)},
    'side':  {'neck': (0, 0), 'crown': (0, -0.372), 'eyes': (SEX, EY), 'brows': (SEX, BY), 'mouth': (SMX, MY)},
}

def canvas(): return Cv(HP, *BOX)
def ell(c, x, y, rx, ry): return c.mask(lambda d, P: d.ellipse([*P(x-rx, y-ry), *P(x+rx, y+ry)], fill=255))
def rrect(c, x0, y0, x1, y1, r): return c.mask(lambda d, P: d.rounded_rectangle([*P(x0, y0), *P(x1, y1)], radius=r*HP*SS, fill=255))
def shape(c, pts, it=2): return poly(c, chaikin(pts, it) if it else pts)
def line(c, pts, col, w):
    m = c.mask(lambda d, P: d.line([P(*p) for p in pts], fill=255, width=max(1, int(w*HP*SS)), joint='curve'))
    c.img[m] = (*col, 255)

# ------------------------------------------------ base (skin, ears, nose; NO hair)
def base(c, v):
    if v in ('front', 'back'):
        for s in (-1, 1): c.paint(ell(c, s*0.1900, -0.145, 0.0415, 0.055), ORANGE, ORANGE_SH, dx=0.010)
        c.paint(rrect(c, -0.172, -0.372, 0.172, 0.009, 0.030), ORANGE, ORANGE_SH, dx=0.016)
        line(c, [(-0.160, -0.345), (-0.160, -0.020)], LIGHT, 0.008)
        if v == 'front':
            line(c, [(0.158, -0.345), (0.158, -0.020)], LIGHT, 0.006)
            c.paint(ell(c, 0, NY, 0.020, 0.022), LIGHT, ORANGE_SH, dx=0.008)
    else:
        c.paint(ell(c, 0.160, NY, 0.020, 0.022), LIGHT, ORANGE_SH, dx=0.006)
        c.paint(rrect(c, -0.180, -0.372, 0.165, 0.009, 0.022), ORANGE, None)
        line(c, [(0.151, -0.350), (0.151, -0.015)], LIGHT, 0.012)
        c.paint(rrect(c, -0.140, -0.198, -0.072, -0.093, 0.014), ORANGE, ORANGE_SH, dx=0.012)

# ------------------------------------------------ face parts
def eyes(c, v, kind):
    xs = (-EX, EX) if v == 'front' else (SEX,)
    for x in xs:
        y = EY
        if kind == 'blink': line(c, [(x-0.020, y), (x, y+0.006), (x+0.020, y)], BLACK, 0.008)
        elif kind == 'happy': line(c, [(x-0.022, y+0.008), (x, y-0.012), (x+0.022, y+0.008)], BLACK, 0.010)
        else:
            rx, ry = (0.022, 0.036) if kind == 'wide' else (0.0145, 0.028)
            c.paint(ell(c, x, y, rx, ry), BLACK, None, outline=0.0002)
            if kind == 'wide': c.paint(ell(c, x+0.006, y-0.012, 0.006, 0.008), WHITE, None, outline=0.0002)

def brows(c, v, kind):
    sides = (-1, 1) if v == 'front' else (1,)
    for s in sides:
        x = s*EX if v == 'front' else SEX
        inner, outer = x-s*0.030, x+s*0.030
        di, do, mid = {'neutral': (0, 0, -0.008), 'raised': (-0.022, -0.020, -0.030), 'angry': (0.022, -0.012, 0.002), 'sad': (-0.020, 0.014, -0.006)}[kind]
        line(c, [(inner, BY+di), (x, BY+mid), (outer, BY+do)], BLACK, 0.009)

def mouth(c, v, kind):
    x, y = (0.0, MY) if v == 'front' else (SMX, MY)
    w = 0.050 if v == 'front' else 0.034
    DARK, TONGUE = (105, 25, 40), (225, 95, 115)
    if kind.startswith('closed'):
        k = {'closed': 0.004, 'closed_smile': 0.020, 'closed_sad': -0.016}[kind]
        line(c, [(x-w*0.8, y-k*0.5), (x, y+k*0.5), (x+w*0.8, y-k*0.5)], DARK, 0.009)
    else:
        ry = 0.014 if kind == 'half' else 0.028
        c.paint(ell(c, x, y, w*(0.80 if kind == 'half' else 0.72), ry), DARK, None)
        if kind == 'open': c.paint(ell(c, x, y+ry*0.52, w*0.45, ry*0.34), TONGUE, None, outline=0.0002)

# ------------------------------------------------ hair
def shine(c, pts): line(c, pts, (250, 250, 250), 0.006)

def hair_short(c, v):
    if v == 'front':
        c.paint(shape(c, [(-0.205, -0.190), (-0.222, -0.330), (-0.150, -0.398), (-0.030, -0.409), (0.100, -0.402), (0.200, -0.350),
                          (0.232, -0.300), (0.200, -0.190), (0.172, -0.275), (0.120, -0.245), (0.090, -0.305), (0.030, -0.262),
                          (-0.010, -0.310), (-0.075, -0.250), (-0.100, -0.300), (-0.160, -0.255), (-0.180, -0.280)], 1), BLACK)
    else:
        c.paint(shape(c, [(-0.222, -0.300), (-0.160, -0.395), (-0.020, -0.409), (0.120, -0.400), (0.212, -0.330), (0.215, -0.180),
                          (0.185, -0.075), (0.120, -0.105), (0.070, -0.050), (0.000, -0.095), (-0.070, -0.045), (-0.130, -0.100),
                          (-0.190, -0.070), (-0.218, -0.170)], 1), BLACK)
    shine(c, [(-0.150, -0.350), (-0.070, -0.385), (0.040, -0.386)])

def hair_long(c, v):
    if v == 'front':
        m = shape(c, [(-0.245, 0.045), (-0.240, -0.300), (-0.140, -0.407), (0.140, -0.407), (0.240, -0.300), (0.245, 0.045),
                      (0.165, 0.030), (0.158, -0.285), (-0.158, -0.285), (-0.165, 0.030)], 2)
    elif v == 'back':
        m = shape(c, [(-0.245, 0.060), (-0.240, -0.300), (-0.140, -0.407), (0.140, -0.407), (0.240, -0.300), (0.245, 0.060),
                      (0.000, 0.085)], 2)
    else:
        m = shape(c, [(-0.265, 0.055), (-0.240, -0.300), (-0.120, -0.407), (0.070, -0.407), (0.178, -0.340), (0.176, -0.270),
                      (0.040, -0.255), (0.000, -0.170), (0.005, 0.040), (-0.120, 0.070)], 2)
    c.paint(m, (60, 34, 24), (42, 22, 16), dx=0.014); shine(c, [(-0.150, -0.350), (-0.060, -0.384), (0.050, -0.384)])

# ------------------------------------------------ headwear, mask, glasses
def cloth(c, m, col, sh, pattern=False):
    c.paint(m, col, sh, dx=0.016)
    if pattern:
        inner = (c.img[..., 3] > 0) & m & (c.img[..., :3] != BLACK).any(2)
        yy, xx = np.mgrid[0:c.h, 0:c.w]; step = int(0.030*HP*SS); t = int(0.0055*HP*SS)
        grid = (((xx+yy) % step) < t) | (((xx-yy) % step) < t)
        c.img[inner & grid] = (*RED, 255)

def shemagh(c, v):
    if v == 'front':
        pts = [(-0.250, 0.085), (-0.232, -0.310), (-0.150, -0.425), (0.150, -0.425), (0.232, -0.310), (0.250, 0.085),
               (0.168, 0.040), (0.162, -0.290), (-0.162, -0.290), (-0.168, 0.040)]
    elif v == 'back':
        pts = [(-0.250, 0.060), (-0.232, -0.310), (-0.150, -0.425), (0.150, -0.425), (0.232, -0.310), (0.250, 0.060), (0.000, 0.125)]
    else:
        pts = [(-0.280, 0.095), (-0.235, -0.310), (-0.135, -0.425), (0.090, -0.425), (0.194, -0.330), (0.188, -0.270),
               (0.020, -0.270), (-0.010, -0.150), (0.030, 0.050), (-0.140, 0.040)]
    cloth(c, shape(c, pts, 1), WHITE, (205, 205, 212), pattern=True)
    x0, x1 = (-0.205, 0.205) if v != 'side' else (-0.205, 0.180)
    for y in (-0.362, -0.330): c.paint(rrect(c, x0, y, x1, y+0.026, 0.012), (24, 22, 26), None)

def taqiya(c, v):
    x0, x1 = (-0.180, 0.180) if v != 'side' else (-0.188, 0.173)
    m = (ell(c, (x0+x1)/2, -0.340, (x1-x0)/2, 0.095) & rrect(c, -0.3, -0.5, 0.3, -0.340, 0)) | rrect(c, x0, -0.384, x1, -0.305, 0.012)
    c.paint(m, WHITE, (208, 208, 214), dx=0.018)
    line(c, [(x0+0.014, -0.325), (x1-0.014, -0.325)], (190, 190, 198), 0.005)
    for i in range(1, 7):
        x = x0+(x1-x0)*i/7; line(c, [(x-0.010, -0.342), (x, -0.362), (x+0.010, -0.342)], (190, 190, 198), 0.004)

def turban(c, v):
    x0, x1 = (-0.215, 0.215) if v != 'side' else (-0.220, 0.190)
    mid = (x0+x1)/2
    c.paint(ell(c, mid, -0.398, (x1-x0)/2*0.84, 0.090), CREAM, CREAM_SH, dx=0.020)
    c.paint(rrect(c, x0, -0.386, x1, -0.285, 0.022), CREAM, CREAM_SH, dx=0.020)
    for a, b in (((x0+0.02, -0.300), (mid+0.04, -0.358)), ((mid-0.08, -0.283), (x1-0.05, -0.352)), ((x0+0.07, -0.385), (mid+0.09, -0.455))):
        line(c, [a, b], CREAM_SH, 0.007)

def mask(c, v):
    """domino (disguise) mask; the eye holes keep the eye layer visible"""
    COL, SH = (40, 60, 130), (28, 42, 96)
    if v == 'front':
        c.paint(shape(c, [(-0.180, -0.186), (-0.070, -0.201), (0, -0.169), (0.070, -0.201), (0.180, -0.186), (0.160, -0.096),
                          (0.070, -0.079), (0, -0.111), (-0.070, -0.079), (-0.160, -0.096)], 2), COL, SH, dx=0.010)
        holes = [(-EX, -0.136), (EX, EY)]
    else:
        c.paint(shape(c, [(0.015, -0.183), (0.105, -0.199), (0.182, -0.173), (0.180, -0.101), (0.105, -0.081), (0.025, -0.109)], 2), COL, SH, dx=0.010)
        line(c, [(0.025, -0.146), (-0.050, -0.141)], COL, 0.010); holes = [(SEX, -0.136)]
    for x, y in holes:
        m = ell(c, x, y, 0.030, 0.036); ring = ell(c, x, y, 0.034, 0.040) & ~m
        c.img[ring] = (*BLACK, 255); c.img[m] = 0

def glasses(c, v):
    xs = (-EX, EX) if v == 'front' else (SEX,)
    FRAME = (30, 30, 36)
    for x in xs:
        o = rrect(c, x-0.050, -0.181, x+0.050, -0.091, 0.026); i = rrect(c, x-0.040, -0.171, x+0.040, -0.101, 0.018)
        c.img[o & ~i] = (*FRAME, 255)
    if v == 'front':
        line(c, [(-0.026, -0.146), (0.026, -0.146)], FRAME, 0.009)
        for s in (-1, 1): line(c, [(s*0.122, -0.146), (s*0.190, -0.139)], FRAME, 0.009)
    else: line(c, [(0.055, -0.146), (-0.045, -0.139), (-0.065, -0.101)], FRAME, 0.009)

# name: (slot, z, views, draw, status, extra)
F, FS, FBS = ('front',), ('front', 'side'), ('front', 'back', 'side')
LAYERS = {'base': ('neck', 0, FBS, base, {})}
for k in ('closed', 'closed_smile', 'closed_sad', 'half', 'open'): LAYERS['mouth_'+k] = ('mouth', 1, FS, lambda c, v, k=k: mouth(c, v, k), {})
for k in ('neutral', 'blink', 'happy', 'wide'): LAYERS['eyes_'+k] = ('eyes', 2, FS, lambda c, v, k=k: eyes(c, v, k), {})
for k in ('neutral', 'raised', 'angry', 'sad'): LAYERS['brows_'+k] = ('brows', 3, FS, lambda c, v, k=k: brows(c, v, k), {})
LAYERS.update({'mask': ('eyes', 4, FS, mask, {}), 'glasses': ('eyes', 5, FS, glasses, {}),
               'wig_short': ('crown', 6, FBS, hair_short, {}), 'wig_long': ('crown', 6, FBS, hair_long, {}),
               'shemagh': ('crown', 7, FBS, shemagh, {'hides_hair': True}), 'taqiya': ('crown', 7, FBS, taqiya, {'hides_hair': True}),
               'turban': ('crown', 7, FBS, turban, {'hides_hair': True})})

HEADWEAR_DROP = 0.041      # the drawn box top is 0.331 above the neck (code-drawn hats were fitted at 0.372)

def draw_all(force=False):
    mf = os.path.join(OUT, 'manifest.json')
    if os.path.exists(mf) and not force: return
    man = {'pixels_per_H': HP, 'neck_definition': 'neck pivot = spec row 0.407 (collar top)', 'slots': SLOTS, 'layers': {}}
    drawn = from_drawing.layers()
    table = dict(LAYERS, ears=('neck', -1, ('front', 'back'), None, {}))
    for name, (slot, z, views, fn, extra) in table.items():
        e = dict(slot=slot, z=z, views={}, **extra)
        for v in views:
            os.makedirs(os.path.join(OUT, v), exist_ok=True)
            status = 'temporary (drawn by code)'
            sx, sy = SLOTS[v][slot]
            if (name, v) in drawn:
                crop, neck = drawn[(name, v)]
                pivot = (neck[0]+sx*HP, neck[1]+sy*HP)
                status = 'from the three-view drawing'
                if name in ('mouth_half', 'mouth_open'): status = 'derived from the drawn mouth'
            else:
                c = canvas(); fn(c, v); img, org = c.finish()
                ys, xs = np.nonzero(img[..., 3] > 0); crop = img[ys.min():ys.max()+1, xs.min():xs.max()+1]
                drop = HEADWEAR_DROP if extra.get('hides_hair') else 0.0
                pivot = (org[0]+sx*HP-xs.min(), org[1]+(sy-drop)*HP-ys.min())
            Image.fromarray(crop).save(os.path.join(OUT, v, name+'.png'))
            solid = np.nonzero(crop[..., 3] > 127)
            e['views'][v] = {'png': '%s/%s.png' % (v, name), 'pivot_px': [round(float(pivot[0]), 2), round(float(pivot[1]), 2)],
                             'size_H': [round((solid[1].max()-solid[1].min()+1)/HP, 4), round((solid[0].max()-solid[0].min()+1)/HP, 4)],
                             'status': status}
        man['layers'][name] = e
    json.dump(man, open(mf, 'w'), indent=1)

if __name__ == '__main__':
    draw_all(force=True)
