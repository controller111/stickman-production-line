"""Motion JSON -> joint positions of the slim body. Units H, x right (side: forward), y up, angles CCW (character faces right in side)."""
import math, numpy as np
from . import solve, motion as M
SPEC, K = solve.SPEC, solve.SCALE

def front(mot, view, p):
    J, info = solve.pose(mot, view, p)
    rs = solve.RIGHT_SIGN[view]; O = {'view': view, 'neck': J['neck'][:2], 'pelvis': J['pelvis'][:2]}
    for s, tag in (('r', 'a'), ('l', 'b')):
        for n in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'): O[n+'_'+tag] = J[n+'_'+s][:2]
        O['sign_'+tag] = rs if s == 'r' else -rs
        O['foot_'+tag] = info['tilt']; O['depth_'+tag] = float(J['ankle_'+s][2])*(1 if view == 'front' else -1)
    O['torso'] = -math.degrees(math.atan2(*(O['neck']-O['pelvis'])))+0.0 if np.any(O['neck']-O['pelvis']) else 0.0
    O['torso'] = math.degrees(math.atan2(-(O['neck']-O['pelvis'])[0], (O['neck']-O['pelvis'])[1]))
    O['head'] = info['roll']+info['head_tilt']      # head_tilt is 0 unless a motion asks for a nod
    return O

L = lambda a, b: math.hypot(SPEC['front'][b][0]-SPEC['front'][a][0], SPEC['front'][b][1]-SPEC['front'][a][1])
UPPER, FORE, THIGH, SHIN = .152, .149, .145, .144
NECK_UP, ANKLE_H = SPEC['neck_up'], SPEC['ankle_h']
# side shoe outline relative to the ankle joint (x forward, y up)
SHOE = [(-.016, .014), (.012, .012), (.030, -.012), (.070, -.022), (.084, -.036), (.080, -.049), (.060, -.053), (-.010, -.053), (-.024, -.040), (-.024, -.012)]

def vec(a, l): a = math.radians(a); return np.array([math.sin(a)*l, -math.cos(a)*l])      # hanging bone at angle a
def rot(a): a = math.radians(a); return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
def shoe_low(angle): return float((np.array(SHOE) @ rot(angle).T)[:, 1].min())

def _fk(c, root):
    """c: side-rig joint angles (parent-relative); root: pelvis position"""
    t = c['torso']; up = rot(t) @ np.array([0.0, 1.0])
    O = {'view': 'side', 'pelvis': root, 'neck': root+up*NECK_UP, 'torso': t, 'head': t+c['head']}
    for tag, s in (('a', 'n'), ('b', 'f')):
        sh = root+rot(t) @ np.array([0.0, 0.268])
        ua = t+c['upper_arm_'+s]; fa = ua+c['forearm_'+s]
        el = sh+vec(ua, UPPER); O['shoulder_'+tag], O['elbow_'+tag], O['wrist_'+tag] = sh, el, el+vec(fa, FORE)
        th = t+c['thigh_'+s]; sn = th+c['shin_'+s]
        kn = root+vec(th, THIGH); O['hip_'+tag], O['knee_'+tag], O['ankle_'+tag] = root, kn, kn+vec(sn, SHIN)
        O['foot_'+tag] = sn+c['foot_'+s]; O['hand_'+tag] = fa; O['sign_'+tag] = 1; O['depth_'+tag] = 1 if s == 'n' else -1
    return O

def side(mot, p):
    S = mot['side']
    get = lambda T, n, q, d=0.0: M.sample(T[n], q) if n in T else d
    if 'ik' in S:                                   # hip + feet given, thigh and shin solved (knee forward)
        T = S['ik']; hip = np.array([get(T, 'hip_x', p)*K, get(T, 'hip_height', p)*K])
        c = {'torso': -0.0, 'head': get(T, 'head', p)}; c['torso'] = get(T, 'torso', p)
        legs = {}
        for s in 'nf':
            q = p+S.get('offset', {}).get(s, 0.0)
            g = lambda n: get(T, n+'_'+s, q, get(T, n, q))
            ang = g('foot_angle'); ankle = np.array([g('foot_x')*K, max(0.0, g('foot_y'))*K-shoe_low(ang)])
            d = ankle-hip; D = float(np.linalg.norm(d))
            if D > THIGH+SHIN+1e-6: D = THIGH+SHIN; ankle = hip+d/np.linalg.norm(d)*D; d = ankle-hip
            bend = math.degrees(math.acos(max(-1, min(1, (THIGH**2+D*D-SHIN**2)/(2*THIGH*D)))))
            th = math.degrees(math.atan2(d[0], -d[1]))+bend; kn = hip+vec(th, THIGH); v = ankle-kn
            legs[s] = (th, math.degrees(math.atan2(v[0], -v[1])), ang)
            for n in ('upper_arm', 'forearm'): c[n+'_'+s] = g(n)
        for s, (th, sn, ang) in legs.items(): c['thigh_'+s], c['shin_'+s], c['foot_'+s] = th-c['torso'], sn-th, ang-sn
        return _fk(c, hip)
    c = {j: M.sample(t, p) for j, t in S['joints'].items()}
    if not mot.get('ground', True):
        return _fk(c, np.array([0.0, M.sample(S['root_height'], p)*K]))
    O = _fk(c, np.array([0.0, 0.0]))
    low = {t: O['ankle_'+t][1]+shoe_low(O['foot_'+t]) for t in 'ab'}; floor = min(low.values())
    for t in 'ab':                                  # planted soles lie flat
        u = min(max((0.018-(low[t]-floor))/0.012, 0), 1); O['foot_'+t] *= 1-u*u*(3-2*u)
    lift = -min(O['ankle_'+t][1]+shoe_low(O['foot_'+t]) for t in 'ab')      # lowest sole exactly on the ground
    return _fk_shift(O, np.array([0.0, lift]))

def _fk_shift(O, d):
    return {k: (v+d if isinstance(v, np.ndarray) else v) for k, v in O.items()}

def standing(view):
    mot = M.load('walk')
    if view == 'side':
        c = {j: 0.0 for j in M.load('walk_slow')['side']['joints']}
        c.update(upper_arm_n=-2, upper_arm_f=-2, forearm_n=8, forearm_f=8)
        return _fk(c, np.array([0.0, THIGH+SHIN+ANKLE_H-0.0015]))
    F = SPEC['front']; rs = solve.RIGHT_SIGN[view]; base = np.array([0.0, ANKLE_H-F['ankle'][1]])
    O = {'view': view, 'pelvis': base, 'neck': base+[0, NECK_UP], 'torso': 0.0, 'head': 0.0}
    for tag, sign in (('a', rs), ('b', -rs)):
        for n in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'):
            O[n+'_'+tag] = base+np.array([sign*F[n][0], F[n][1]])
        O['sign_'+tag] = sign; O['foot_'+tag] = 0.0; O['depth_'+tag] = 0.0
    return O

def at(mot, view, p): return side(mot, p) if view == 'side' else front(mot, view, p)
