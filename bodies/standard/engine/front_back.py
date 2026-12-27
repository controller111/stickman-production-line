"""Front/back renderer. Uses the approved pieces in characters/master-body/master/<view>/ unchanged."""
import os, sys, json, math, numpy as np, cv2
from PIL import Image
from . import solve, motion as M

ROOT = M.ROOT
sys.path.insert(0, os.path.join(ROOT, 'master_body'))
sys.path.insert(0, os.path.join(ROOT, 'characters', 'master-body', 'rig-v03'))
from masterbody import scenebg                      # same park, camera scale and grade as the side view
from masterbody.neck import add_neck
from . import head as headlib
ASSETS = os.path.join(ROOT, 'engine', 'assets')

HPX = 660                 # character height on screen (side view: 726 * 0.909)
GROUND = 905              # ground line: first row BELOW the feet
SS = 2
W, H = scenebg.W, scenebg.H
X0, X1, Y0, Y1 = 660, 1260, 150, 950                # figure work area on screen

def premult(path):
    a = np.asarray(Image.open(path).convert('RGBA')).astype(np.float32)
    a[..., :3] *= a[..., 3:4]/255.0
    return a

def stretch(img, y0, length, s):
    """length scale along the bone: only the shaft between the two joint rings stretches; rings (and hand) keep their shape"""
    r = 0.023*1200+3
    top, bot = y0+r, y0+length-r
    new_bot = bot-(1-s)*length
    if new_bot <= top+2: raise ValueError('scale %.3f too small' % s)
    h, w = img.shape[:2]; nh = int(math.ceil(h-(1-s)*length))+2
    y = np.arange(nh, dtype=np.float32)
    src = np.where(y <= top, y, np.where(y >= new_bot, y+(1-s)*length, top+(y-top)*(bot-top)/(new_bot-top)))
    mx = np.tile(np.arange(w, dtype=np.float32), (nh, 1)); my = np.tile(src[:, None].astype(np.float32), (1, w))
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

class View:
    def __init__(self, view):
        self.view = view; d = os.path.join(ROOT, 'characters', 'master-body', 'master', view)
        self.A = json.load(open(os.path.join(d, 'anchors.json')))
        self.img = {n: premult(os.path.join(d, n+'.png')) for n in ('torso', 'upper_arm', 'forearm', 'thigh', 'shin', 'foot')}
        # the approved limb PNGs clip their rings at the canvas edge, so (like the approved preview) rings are repainted on every joint
        ring = os.path.join(ASSETS, 'ring.png')
        if not os.path.exists(ring):
            from master_kit import Cv
            c = Cv(-.03, -.03, .03, .03); c.ring(0, 0); c.save(ring)
        self.ring = premult(ring); self.ring_pivot = (.03*1200, .03*1200)
        raw = np.asarray(Image.open(os.path.join(d, 'torso.png')).convert('RGBA'))
        t, anchor = add_neck(raw, self.A['torso'], -solve.NECK_UP)
        t = t.astype(np.float32); t[..., :3] *= t[..., 3:4]/255.0
        self.img['torso'], self.A['torso'] = t, anchor
        self.heads = {m: headlib.compose(view, mouth=m) for m in ('closed', 'open')}
        self.sockets = M.load('sockets')
        # foot sprite pre-scaled to the work resolution, so that its lowest solid row is known exactly
        k = HPX*SS/1200.0
        f = self.img['foot']
        self.foot = cv2.resize(f, (round(f.shape[1]*k), round(f.shape[0]*k)), interpolation=cv2.INTER_AREA)
        self.foot_anchor = (self.A['foot'][0]*self.foot.shape[1]/f.shape[1], self.A['foot'][1]*self.foot.shape[0]/f.shape[0])
        self.foot_bottom = int(np.nonzero((self.foot[..., 3] >= 128).any(1))[0].max())+1

    def px(self, q, area=(X0, Y0, X1, Y1)):          # H units -> work-canvas pixels
        return np.array([(W/2+q[0]*HPX-area[0])*SS, (GROUND-q[1]*HPX-area[1])*SS])

    def arm_image(self, hand):
        n = 'forearm' if hand == 'relaxed' else 'forearm_'+hand
        if n not in self.img:
            self.img[n] = premult(os.path.join(ROOT, 'characters', 'master-body', 'master', self.view, n+'.png'))
        return self.img[n]

    @staticmethod
    def paste(canvas, img, pivot, at, angle=0.0, k=HPX*SS/1200.0):
        """angle: degrees, + turns the hanging end toward screen right"""
        t = math.radians(angle); c, s = math.cos(t), math.sin(t)
        A = np.array([[c, s], [-s, c]])*k
        Mx = np.zeros((2, 3)); Mx[:, :2] = A; Mx[:, 2] = at-A@np.array(pivot, float)
        h, w = img.shape[:2]                       # warp only the region the piece covers
        c4 = (A@np.array([[0, w, w, 0], [0, 0, h, h]], float)).T+Mx[:, 2]
        x0, y0 = np.maximum(np.floor(c4.min(0)).astype(int)-2, 0)
        x1, y1 = np.minimum(np.ceil(c4.max(0)).astype(int)+2, [canvas.shape[1], canvas.shape[0]])
        if x1 <= x0 or y1 <= y0: return
        Mx[:, 2] -= (x0, y0)
        wp = np.clip(cv2.warpAffine(img, Mx, (int(x1-x0), int(y1-y0)), flags=cv2.INTER_LINEAR), 0, 255)
        roi = canvas[y0:y1, x0:x1]; roi[:] = wp+roi*(1-wp[..., 3:4]/255.0)

    def figure(self, mot, p, mouth='closed', props=None, ch=None, head=None, skin=False):
        """-> (premultiplied RGBA of the work area at 1x, layers for measuring, metrics)"""
        J, info = solve.pose(mot, self.view, p) if ch is None else solve.build(ch, self.view, mot.get('ground', True))
        area = tuple(mot.get('area', (X0, Y0, X1, Y1)))
        X0_, Y0_, X1_, Y1_ = area
        cw, chh = (X1_-X0_)*SS, (Y1_-Y0_)*SS
        new = lambda: np.zeros((chh, cw, 4), np.float32)
        scr = {n: self.px(v, area) for n, v in J.items()}
        tilt = info['tilt']
        # feet first: placed on whole pixel rows so the stance sole sits exactly on the ground line
        legs, met = {}, {'scale': {}, 'angle': {}}
        for side in 'rl':
            fc = new(); lift = info['lift'][side]
            if info['free']:                                     # airborne body: the shoe turns with the body
                ankle = scr['ankle_'+side]
                self.paste(fc, self.foot, self.foot_anchor, ankle, tilt, k=1.0)
            else:
                bottom = (GROUND-Y0_)*SS - (SS*int(round(lift*HPX)))
                top = bottom-self.foot_bottom
                ankle = np.array([scr['ankle_'+side][0], top+self.foot_anchor[1]])
                self.paste(fc, self.foot, self.foot_anchor, ankle, k=1.0)
            scr['ankle_'+side] = ankle
            legs[side] = [new(), new(), fc]
        def bone(canvas, name, a, b, rest, label):
            d = scr[b]-scr[a]; ang = math.degrees(math.atan2(d[0], d[1])); s = float(np.hypot(*d))/(rest*HPX*SS)
            met['scale'][label] = s; met['angle'][label] = ang
            x, y = self.A[name]
            img = self.arm_image(mot.get('hand', 'relaxed')) if name == 'forearm' else self.img[name]
            self.paste(canvas, stretch(img, y, self.A['_len'][name]*1200, s), (x, y), scr[a], ang)
        behind_arms = new()
        for side in 'rl':
            bone(legs[side][0], 'thigh', 'hip_'+side, 'knee_'+side, solve.THIGH, 'thigh_'+side)
            bone(legs[side][1], 'shin', 'knee_'+side, 'ankle_'+side, solve.SHIN, 'shin_'+side)
            bone(behind_arms, 'upper_arm', 'shoulder_'+side, 'elbow_'+side, solve.UPPER, 'upper_arm_'+side)
            bone(behind_arms, 'forearm', 'elbow_'+side, 'wrist_'+side, solve.FORE, 'forearm_'+side)
            for c, j in ((legs[side][0], 'hip_'), (legs[side][0], 'knee_'), (legs[side][1], 'knee_'), (legs[side][1], 'ankle_'), (legs[side][2], 'ankle_'),
                         (behind_arms, 'elbow_'), (behind_arms, 'wrist_')):
                self.paste(c, self.ring, self.ring_pivot, scr[j+side])
        def over(dst, src): dst[:] = src+dst*(1-src[..., 3:4]/255.0)
        fig = new()
        def attach(layer):
            for name, (img, pivot) in (props or {}).items():
                so = self.sockets[name]
                if so['layer'][self.view] != layer: continue
                at = scr[so['joint']]+np.array(so['offset'])*HPX*SS
                self.paste(fig, img, pivot, at)
        if skin:                                    # continuous limbs instead of the rigid pieces and rings
            from . import skin as S
            W_ = lambda n: S.widths(self.img[n], self.A[n], self.A['_len'][n]*1200)
            hpx = HPX*SS; behind_arms = new()
            for side in 'rl':
                j = lambda n: scr[n+'_'+side]
                foot = new(); self.paste(foot, self.foot, self.foot_anchor, j('ankle'), tilt, k=1.0)
                leg = foot.copy(); S.limb(leg, j('hip'), j('knee'), j('ankle'), W_('thigh'), W_('shin'), hpx)
                legs[side] = [new(), leg, foot]
                inset = np.array([(scr['pelvis'][0]-j('shoulder')[0])*0.12, 0.020*hpx])     # the arm starts inside the torso
                S.limb(behind_arms, j('shoulder')+inset, j('elbow'), j('wrist'), W_('upper_arm'), W_('forearm'), hpx)
                S.hand(behind_arms, j('wrist'), j('elbow'), -solve.RIGHT_SIGN[self.view] if side == 'r' else solve.RIGHT_SIGN[self.view], hpx)
        attach('behind')
        over(fig, behind_arms)
        # nearer leg (larger depth toward the camera) is drawn last
        toward = 1 if self.view == 'front' else -1
        for side in sorted('rl', key=lambda s: toward*J['ankle_'+s][2]):
            if skin: over(fig, legs[side][1])       # foot and leg in one layer, the leg covering the ankle
            else: over(fig, legs[side][0]); over(fig, legs[side][1]); over(fig, legs[side][2])
        # torso and head turn with the same sense as the joints
        self.paste(fig, self.img['torso'], self.A['torso'], scr['pelvis'], info['roll']+tilt)
        for j in (() if skin else ('shoulder_r', 'shoulder_l', 'hip_r', 'hip_l')):
            self.paste(fig, self.ring, self.ring_pivot, scr[j])
        hi, meta = head if head else self.heads[mouth if mouth in self.heads else 'closed']   # head: from engine.head.compose
        self.paste(fig, hi, meta['neck'], scr['neck'], info['roll']+info['head_tilt'], k=HPX*SS/meta['pixels_per_H'])
        attach('front')
        down = lambda c: cv2.resize(c, (X1_-X0_, Y1_-Y0_), interpolation=cv2.INTER_AREA)
        legs1 = {s: [down(c) for c in legs[s]] for s in 'rl'}
        met.update(J=J, info=info, area=area, scr={n: v/SS+np.array([X0_, Y0_]) for n, v in scr.items()})
        return down(fig), legs1, met

_bg = None
def background():
    global _bg
    if _bg is None:
        L = scenebg.make_layers(); bg, gy = scenebg.compose(L, 0.0, scenebg.CAM_Y0, 1.0)
        _bg = scenebg.shadow(bg, gy, W/2, scenebg.BASE_K)
    return _bg

_layers = None
def sky(t):
    """same park seen scrolling under a flying character (no contact shadow)"""
    global _layers
    if _layers is None: _layers = scenebg.make_layers()
    return scenebg.compose(_layers, 420.0*t, scenebg.CAM_Y0, 1.0)[0]

def frame(view_obj, mot, f, **kw):
    p = (f/mot['fps'])/mot['period_s']
    fig, legs, met = view_obj.figure(mot, p, **kw)
    x0, y0, x1, y1 = met['area']
    out = (background() if mot.get('ground', True) else sky(f/mot['fps'])).copy(); roi = out[y0:y1, x0:x1]
    roi[:] = fig[..., :3]+roi*(1-fig[..., 3:4]/255.0)
    return scenebg.finish(out, f), fig, legs, met
