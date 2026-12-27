"""Cuts the head layers out of the approved three-view drawing (assets/ref/three_view.png). Nothing is redrawn except
what the hair or a removed feature was covering, and the open mouths, which are stretched from the drawn mouth.
All numbers are pixels of the drawing (2048x1152): figure 610 px = 1 H, top of hair y=294, so neck y = 542.27."""
import os, numpy as np, cv2
from PIL import Image
SHEET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'ref', 'three_view.png')
FIG, HP = 610.0, 1200
K = HP/FIG
NECK_Y = 294+0.407*FIG
NECK_X = {'front': 689.0, 'back': 1408.5, 'side': 1066.0}
BOX_TOP, CHIN = 340.0, 535.0                # top is hidden under the hair (anything 333..401 fits)
BOX = {'front': [(580.5, BOX_TOP), (793, BOX_TOP), (791, CHIN), (585, CHIN)],
       'back':  [(1304.5, BOX_TOP), (1512.5, BOX_TOP), (1512.5, CHIN), (1304.5, CHIN)],
       'side':  [(958, BOX_TOP), (1157, BOX_TOP), (1157, 521), (1089, 541.5), (962, 519)]}
WIN = (270, 560)                             # rows cropped for every view
XR = {'front': (520, 860), 'back': (1245, 1575), 'side': (880, 1225)}
INK = (20, 16, 18)

class Crop:
    def __init__(self, view):
        x0, x1 = XR[view]; self.x0, self.y0, self.view = x0, WIN[0], view
        c = Image.open(SHEET).convert('RGB').crop((x0, WIN[0], x1, WIN[1]))
        self.a = np.array(c.resize((round(c.width*K), round(c.height*K)), Image.BICUBIC))
        self.h, self.w = self.a.shape[:2]
    def P(self, x, y): return ((x-self.x0)*K, (y-self.y0)*K)
    def poly(self, pts):
        m = np.zeros((self.h, self.w), np.uint8); cv2.fillPoly(m, [np.round([self.P(*p) for p in pts]).astype(np.int32)], 1, cv2.LINE_8); return m
    def rect(self, x0, y0, x1, y1): return self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    def rgba(self, rgb, mask):
        soft = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8)*255, 0, 255)
        return np.dstack([rgb, soft.astype(np.uint8)])
    def layer(self, rgba):
        """crop to content -> (png array, neck pivot inside it)"""
        ys, xs = np.nonzero(rgba[..., 3] > 0); nx, ny = self.P(NECK_X[self.view], NECK_Y)
        return rgba[ys.min():ys.max()+1, xs.min():xs.max()+1].copy(), (nx-xs.min(), ny-ys.min())

def ell(n): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

def skin_of(a):
    r, g, b = a[..., 0].astype(int), a[..., 1].astype(int), a[..., 2].astype(int)
    return ((r > 140) & (g > 80) & (r-b > 70)).astype(np.uint8)

def hair_mask(c):
    dark = (c.a.max(2) < 70).astype(np.uint8) & c.rect(XR[c.view][0], WIN[0], XR[c.view][1], CHIN+8 if c.view != 'back' else CHIN+2)
    core = cv2.morphologyEx(dark, cv2.MORPH_OPEN, ell(19))
    n, lab, st, _ = cv2.connectedComponentsWithStats(core)
    core = (lab == 1+np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    for _ in range(16): core = cv2.dilate(core, ell(3)) & dark        # recover the spike tips, not the box outline
    cnt, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    fill = np.zeros_like(core); cv2.drawContours(fill, [max(cnt, key=cv2.contourArea)], -1, 1, -1)   # keeps the white shine
    return fill & (1-cv2.dilate(skin_of(c.a), ell(3)))

def plane(c, clean_rows):
    """the bare box: each column takes the drawing's own colour from a band with no hair/feature; outline redrawn"""
    box = c.poly(BOX[c.view]); skin = skin_of(c.a) & cv2.erode(box, ell(11))
    y0, y1 = [int(c.P(0, y)[1]) for y in clean_rows]
    cols, have = np.zeros((c.w, 3)), np.zeros(c.w, bool)
    for x in range(c.w):
        px = c.a[y0:y1, x][skin[y0:y1, x] > 0]
        if len(px) > (y1-y0)//2: cols[x], have[x] = np.median(px, 0), True
    idx = np.nonzero(have)[0]
    for ch in range(3): cols[:, ch] = np.interp(np.arange(c.w), idx, cols[idx, ch])
    cols = np.stack([cv2.medianBlur(cols[:, ch].astype(np.float32)[None], 5)[0] for ch in range(3)], 1)
    if c.view == 'side':                                     # one even side face: stray hair-shadow columns removed
        inner = slice(idx.min()+12, idx.max()-12)
        cols[inner] = np.median(cols[idx], 0)
    rgb = np.repeat(cols[None].astype(np.uint8), c.h, 0)
    edge = box & (1-cv2.erode(box, ell(9)))
    rgb[edge > 0] = INK
    return rgb, box

def feature(c, window, pink=False):
    """a drawn feature as its own cut-out (ink, plus the pink of the mouth)"""
    w = c.rect(*window); dark = (c.a.max(2) < 95).astype(np.uint8)
    if pink:
        r, g = c.a[..., 0].astype(int), c.a[..., 1].astype(int)
        dark |= ((r > 120) & (r-g > 55) & (c.a[..., 2] > 70)).astype(np.uint8)
    m = dark & w
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    wy0, wy1 = [int(c.P(0, y)[1]) for y in (window[1], window[3])]
    keep = np.zeros_like(m)
    for i in range(1, n):
        top = st[i, cv2.CC_STAT_TOP]; bot = top+st[i, cv2.CC_STAT_HEIGHT]
        wide = st[i, cv2.CC_STAT_WIDTH] >= (window[2]-window[0])*K-2            # an outline crossing the window
        inside = top > wy0+1 and bot < wy1-1 if not pink else not wide
        if st[i, cv2.CC_STAT_AREA] > 25 and inside: keep[lab == i] = 1
    if pink:
        cnt, _ = cv2.findContours(cv2.morphologyEx(keep, cv2.MORPH_CLOSE, ell(5)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(keep, cnt, -1, 1, -1)
    return keep

def stretched(layer, pivot, sx, sy):
    """mouth opened by stretching the drawn one about its own bottom edge (it never passes the chin)"""
    h, w = layer.shape[:2]; big = cv2.resize(layer, (round(w*sx), round(h*sy)), interpolation=cv2.INTER_CUBIC)
    cx, bot = w/2, h
    return big, (pivot[0]-cx+big.shape[1]/2, pivot[1]-bot+big.shape[0])

def layers():
    """-> {(layer, view): (rgba, neck_pivot_px)}"""
    out = {}
    F, B, S = Crop('front'), Crop('back'), Crop('side')
    for c in (F, B, S): out[('wig_short', c.view)] = c.layer(c.rgba(c.a, hair_mask(c)))
    # front face plane: clean band under the nose, above the mouth; the nose belongs to the plane
    rgb, box = plane(F, (500, 508)); nose = feature(F, (668, 478, 712, 503))
    face = F.rgba(rgb, box)
    cnt, _ = cv2.findContours(nose, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    around = np.zeros_like(nose); cv2.drawContours(around, [cv2.convexHull(np.vstack(cnt))], -1, 1, -1)
    around = cv2.dilate(around, ell(7)); face[..., :3][around > 0] = F.a[around > 0]     # the drawn nose, light fill included
    out[('base', 'front')] = F.layer(face)
    # ears: the sideburns cover the join, so the ear is carried under the box edge (it sits BEHIND the box);
    # the right one is partly under the hair, so it is the mirror of the left one
    ear = F.poly([(547.5, 421), (592, 421), (592, 484), (548.5, 479)])
    seen = ear & (1-cv2.dilate(hair_mask(F), ell(3))) & skin_of(F.a)
    rgbE = F.a.copy(); rgbE[(ear > 0) & (seen == 0)] = np.median(F.a[seen > 0], 0)
    rgbE[(ear & (1-cv2.erode(ear, ell(9)))) > 0] = INK
    left = F.rgba(rgbE, ear); axis = int(round(F.P(NECK_X['front'], 0)[0]))
    both = left.copy(); xs = np.nonzero(ear.any(0))[0]
    for x in xs:
        mx = 2*axis-x
        if 0 <= mx < F.w: both[:, mx] = np.where(left[:, x, 3:4] > 0, left[:, x], both[:, mx])
    out[('ears', 'front')] = F.layer(both)
    img, piv = F.layer(both); nxF = piv[0]
    out[('ears', 'back')] = (img, piv)
    rgbB, boxB = plane(F, (500, 508))        # back of the box: same colours, no face
    shift = int(round((NECK_X['back']-B.x0-(NECK_X['front']-F.x0))*K))
    rgbB = np.roll(rgbB, shift, 1); boxB = B.poly(BOX['back'])
    edge = boxB & (1-cv2.erode(boxB, ell(9))); rgbB = rgbB[:, :B.w] if rgbB.shape[1] >= B.w else np.pad(rgbB, ((0, 0), (0, B.w-rgbB.shape[1]), (0, 0)), 'edge')
    rgbB[edge > 0] = INK
    out[('base', 'back')] = B.layer(B.rgba(rgbB, boxB))
    out[('eyes_neutral', 'front')] = F.layer(F.rgba(F.a, feature(F, (640, 440, 744, 482))))
    out[('brows_neutral', 'front')] = F.layer(F.rgba(F.a, feature(F, (625, 412, 760, 437))))
    m = F.layer(F.rgba(F.a, feature(F, (645, 506, 690, 532.5), pink=True)))
    out[('mouth_closed', 'front')] = m
    out[('mouth_half', 'front')] = stretched(*m, 1.12, 1.22)
    out[('mouth_open', 'front')] = stretched(*m, 1.25, 1.50)
    # side
    rgb, box = plane(S, (500, 505)); face = S.rgba(rgb, box)
    hair = hair_mask(S)
    nose = S.rect(1155, 472, 1186, 502) & (S.a.min(2) < 235).astype(np.uint8)
    face[nose > 0] = np.dstack([S.a, np.full((S.h, S.w), 255, np.uint8)])[nose > 0]
    earbox = S.poly([(986, 436), (1013, 431), (1019, 497), (989, 500)])
    ear = earbox & (1-cv2.dilate(hair, ell(3)))
    orange = np.median(S.a[(ear & skin_of(S.a)) > 0], 0)
    face[..., :3][earbox > 0] = orange; face[..., :3][ear > 0] = S.a[ear > 0]
    face[..., :3][(earbox & (1-cv2.erode(earbox, ell(7)))) > 0] = INK
    out[('base', 'side')] = S.layer(face)
    out[('eyes_neutral', 'side')] = S.layer(S.rgba(S.a, feature(S, (1114, 428, 1147, 492))))
    out[('brows_neutral', 'side')] = S.layer(S.rgba(S.a, feature(S, (1100, 414, 1146, 437))))
    m = S.layer(S.rgba(S.a, feature(S, (1105, 505, 1143, 533), pink=True)))
    out[('mouth_closed', 'side')] = m
    out[('mouth_half', 'side')] = stretched(*m, 1.10, 1.22)
    out[('mouth_open', 'side')] = stretched(*m, 1.20, 1.45)
    return out
