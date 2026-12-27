"""Side view = the original master_body walk, called as it is. Nothing is re-implemented or changed here."""
import os, sys, hashlib, numpy as np
from .motion import ROOT
sys.path.insert(0, os.path.join(ROOT, 'master_body'))
from masterbody import spec as specmod, kit, walk
from masterbody.rig import world_transforms

def build():
    S = specmod.load(os.path.join(ROOT, 'characters', 'master-body', 'spec.md'))
    return S, walk.Body(S, kit.build(S, walk.HP), None)

def pose_hash(body):
    N, xs, ser, hands = walk.timeline(body, 8.0)
    a = np.round(np.array([ser[k] for k in sorted(ser)], np.float64), 3)
    return hashlib.sha256(a.tobytes()+np.round(xs, 2).tobytes()+repr(hands).encode()).hexdigest()

def frame_hashes(body, S, ids=(0, 30, 90, 160)):
    _, gen = walk.render_frames(body, S, 8.0)
    return {str(f): hashlib.sha256(gen(f).tobytes()).hexdigest() for f in ids}

def shoe_check(body):
    """drawn shoe vs ground on all 192 frames, without and with the planted-foot angle constraint, % of H.
    'centre' = pixel centres (the first report's method), 'edge' = lower edge of the pixel (stricter)."""
    N, xs, ser, _ = walk.timeline(body, 8.0); vmax = max(np.diff(xs)); H = walk.WORLD_H
    def depth(T, s, off):
        R, piv, _ = T['foot_'+s]; p = body.P['foot_'+s]; yy, xx = np.nonzero(p.img[..., 3] > 127)
        q = np.concatenate([np.stack([xx+dx, yy+dy], 1) for dx, dy in off])-np.array(p.pivot)
        return float(piv[1]+(q@R.T)[:, 1].max())/H*100
    methods = {'centre': ((.5, .5),), 'edge': ((0, 0), (1, 0), (0, 1), (1, 1))}
    out = {k+'_'+w: -1e9 for k in methods for w in ('before', 'after')}
    bob_before, bob, step, prev, moved, lift = [], [], 0.0, None, 0.0, 0.0
    for f in range(N):
        pose = {j: float(ser[j][f]) for j in ser}; low, _ = body.lowest(pose)
        T = world_transforms(body.list, body.pose_with_rest(pose), (0, -low)); U = walk.stand_on_level_soles(body, T)
        for k, off in methods.items():
            out[k+'_before'] = max(out[k+'_before'], *(depth(T, s, off) for s in 'nf'))
            out[k+'_after'] = max(out[k+'_after'], *(depth(U, s, off) for s in 'nf'))
        up = float(T['torso'][1][1]-U['torso'][1][1]); lift = max(lift, up)
        for n in T:                                   # anything that moved differently from the whole-body lift
            moved = max(moved, float(np.abs(U[n][1]+np.array([0, up])-T[n][1]).max()))
            if not n.startswith('foot'): moved = max(moved, abs(U[n][2]-T[n][2]))
        ang = np.array([U['foot_n'][2], U['foot_f'][2]])
        if prev is not None: step = max(step, float(np.abs(ang-prev).max()))
        prev = ang
        if f < N-1 and xs[f+1]-xs[f] >= 0.98*vmax: bob.append(float(-U['torso'][1][1])); bob_before.append(float(-T['torso'][1][1]))
    out.update(bob_before_pct=float(np.ptp(bob_before)/H*100), bob_pct=float(np.ptp(bob)/H*100),
               stride_per_cycle_H=body.cycle_dist/H, max_body_lift_px_at_H726=lift,
               other_parts_moved=moved, max_foot_angle_step_deg=step)
    return out

# ---- other motions on the same side rig, driven only by their JSON. The walk above is not involved.
from .motion import sample, load as motion_load
import math, cv2
from masterbody import rig
from masterbody import scenebg
from masterbody.rig import draw

JOINTS = ['torso', 'head']+['%s_%s' % (n, s) for s in 'nf' for n in ('upper_arm', 'forearm', 'hand', 'thigh', 'shin', 'foot')]

def channels(mot, p, body=None):
    S = mot['side']
    if 'ik' in S: return ik_channels(body, mot, p)
    c = {j: sample(S['joints'][j], p) for j in JOINTS}
    c['root_height'] = sample(S['root_height'], p)
    c['root_x'] = 0.0
    return c

_soles = {}
def sole_depth(body, angle):
    """world units from the ankle pivot down to the lowest drawn pixel of the shoe at this foot angle"""
    key = (id(body), round(angle, 3))
    if key not in _soles:
        _soles[key] = walk.shoe_bottom(body, {'foot_n': (rig.rot(angle), np.zeros(2, np.float32), angle)}, 'n')
    return _soles[key]

def ik_channels(body, mot, p):
    """tracks give the hip and the two FEET; thigh and shin angles are solved (knee forward). Lengths never change."""
    S = mot['side']; T = S['ik']; L = body.spec['lengths']; TH, SH = L['thigh'], L['shin']
    get = lambda name, q, d=0.0: sample(T[name], q) if name in T else d
    torso = get('torso', p); hx = get('hip_x', p); hh = get('hip_height', p)
    c = {'torso': torso, 'head': get('head', p), 'root_x': hx, 'root_height': hh}
    for s in 'nf':
        q = p+S.get('offset', {}).get(s, 0.0)
        side_get = lambda name: get(name+'_'+s, q, get(name, q))
        ang = side_get('foot_angle'); lift = max(0.0, side_get('foot_y'))
        ankle_h = sole_depth(body, ang)/walk.WORLD_H+lift
        dx, dy = side_get('foot_x')-hx, hh-ankle_h                      # +dy = ankle below the hip
        D = math.hypot(dx, dy)
        if D > TH+SH+1e-6: raise ValueError('%s: foot out of reach at p=%.3f by %.4f H' % (mot['name'], p, D-TH-SH))
        D = min(D, TH+SH)
        hip_bend = math.degrees(math.acos(max(-1.0, min(1.0, (TH*TH+D*D-SH*SH)/(2*TH*D)))))
        thigh = math.degrees(math.atan2(dx, dy))+hip_bend
        kx, ky = TH*math.sin(math.radians(thigh)), TH*math.cos(math.radians(thigh))
        shin = math.degrees(math.atan2(dx-kx, dy-ky))
        c['thigh_'+s], c['shin_'+s], c['foot_'+s] = thigh-torso, shin-thigh, ang-shin
        for j in ('upper_arm', 'forearm', 'hand'): c[j+'_'+s] = side_get(j)
    return c

def rest_channels(body):
    """standing pose of the side rig (start/end of a transition)"""
    c = {j: 0.0 for j in JOINTS}
    low, _ = body.lowest(c); c['root_height'] = low/walk.WORLD_H; c['root_x'] = 0.0
    return c

def transforms(body, c, level_soles=False):
    T = world_transforms(body.list, body.pose_with_rest({j: c[j] for j in JOINTS}),
                         (c.get('root_x', 0.0)*walk.WORLD_H, -c['root_height']*walk.WORLD_H))
    return walk.stand_on_level_soles(body, T) if level_soles else T

SOCKET_JOINT = {'head': 'head', 'back': 'head', 'hand_r': 'hand_n', 'hand_l': 'hand_f'}   # side rig: n = character's right

def screen(piv, k=scenebg.BASE_K):
    return np.array([scenebg.W/2+(piv[0]-90)*k, scenebg.H/2+(piv[1]-scenebg.CAM_Y0)*k], np.float32)

def skin_figure(body, mot, c):
    """the same side pose with continuous skin; head, torso and shoes are the approved sprites"""
    from . import skin as S
    T = transforms(body, c, mot.get('side', {}).get('level_soles', False))
    canvas = np.zeros((scenebg.H*2, scenebg.W*2, 4), np.float32); k = scenebg.BASE_K*2
    at = lambda piv: screen(piv)*2
    pt = {n: at(v[1]) for n, v in T.items()}
    L = body.spec['lengths']
    def W_(n, length):
        img, org = kit_pieces(body)[n]
        return S.widths(img, org, length*walk.HP)
    hpx = walk.WORLD_H*k
    def sprite(name):
        p = body.P[name]; R, piv, _ = T[name]
        if name.startswith('hand_'): p = body.hand_alt[(name[-1], mot.get('hand', 'relaxed'))]
        draw(canvas, p, R, at(piv), k)
    def wrist(s): return pt['hand_'+s]
    def leg(s):
        sprite('foot_'+s); S.limb(canvas, pt['thigh_'+s], pt['shin_'+s], pt['foot_'+s], W_('thigh', L['thigh']), W_('shin', L['shin']), hpx)
    def arm(s):
        S.limb(canvas, pt['upper_arm_'+s], pt['forearm_'+s], wrist(s), W_('upper_arm', L['upper_arm']), W_('forearm', L['forearm']), hpx); sprite('hand_'+s)
    arm('f'); leg('f'); leg('n'); sprite('torso'); sprite('head'); arm('n')
    return cv2.resize(canvas, (scenebg.W, scenebg.H), interpolation=cv2.INTER_AREA)

_kits = {}
def kit_pieces(body):
    if id(body) not in _kits: _kits[id(body)] = kit.build(body.spec, walk.HP)
    return _kits[id(body)]

def figure(body, mot, c, props=None):
    """-> premultiplied RGBA on the full screen. props: {socket: (premultiplied image, pivot)} as in sockets.json"""
    T = transforms(body, c, mot.get('side', {}).get('level_soles', False))
    canvas = np.zeros((scenebg.H, scenebg.W, 4), np.float32)
    k = scenebg.BASE_K; hand = mot.get('hand', 'relaxed'); sockets = motion_load('sockets')
    def attach(layer):
        for name, (img, pivot) in (props or {}).items():
            so = sockets[name]
            if so['layer']['side'] != layer: continue
            at = screen(T[SOCKET_JOINT[name]][1])+np.array(so['offset'], np.float32)*walk.WORLD_H*k
            box = type('Prop', (), {'img': img, 'pivot': pivot})
            draw(canvas, box, rig.rot(0), at, k*walk.WORLD_H/1200)
    attach('behind')
    for p in sorted(body.list, key=lambda p: p.z):
        R, piv, _ = T[p.name]
        pp = body.hand_alt[(p.name[-1], hand)] if p.name.startswith('hand_') else p
        draw(canvas, pp, R, screen(piv), k)
    attach('front')
    return canvas

_layers = None
def frame(body, mot, f, props=None):
    """ground motions scroll the park at the motion's speed (no foot slide); flying ones use the sky scroll"""
    global _layers
    p = f/mot['fps']/mot['period_s']
    fig = figure(body, mot, channels(mot, p, body), props)
    if not mot.get('ground', True):
        from .front_back import sky
        bg = sky(f/mot['fps'])
    else:
        if _layers is None: _layers = scenebg.make_layers()
        travel = mot.get('speed_H_per_s', 0.0)*(f/mot['fps'])*walk.WORLD_H
        bg, gy_of = scenebg.compose(_layers, travel, scenebg.CAM_Y0, 1.0); gy = gy_of(0) if callable(gy_of) else gy_of
        if 'seat' in mot: bg = bed(bg, gy, mot['seat'])
        bg = scenebg.shadow(bg, gy_of, screen((mot.get('shadow_x_H', 0.0)*walk.WORLD_H, 0))[0], scenebg.BASE_K)
    a = fig[..., 3:4]/255.0
    return scenebg.finish(fig[..., :3]+bg*(1-a), f)

def bed(bg, gy, seat):
    """demo prop only: a bed whose top is exactly at the seat contact height"""
    out = bg.copy(); k = scenebg.BASE_K*walk.WORLD_H
    x1 = int(screen((seat['edge_x_H']*walk.WORLD_H, 0))[0]); x0 = x1-int(0.75*k)
    top, floor = int(round(gy-seat['surface_height_H']*k)), int(round(gy))
    out[top:top+int(0.05*k), x0:x1] = (205, 120, 110)
    out[top+int(0.05*k):floor-int(0.035*k), x0+8:x1-8] = (120, 86, 62)
    for x in (x0+12, x1-32): out[floor-int(0.035*k):floor, x:x+20] = (84, 60, 44)
    return out
