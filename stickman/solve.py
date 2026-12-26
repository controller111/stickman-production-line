"""3D pose -> 2D joints. Every bone ends up as (screen angle, length scale): the two degrees of freedom."""
import math, numpy as np
from .motion import sample

# screen-x sign of the character's right side
RIGHT_SIGN = {'front': -1.0, 'back': 1.0}
# approved joints (fractions of H); x = distance from centreline, y = height above the hip
import json, os
SPEC = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'characters', 'slim', 'spec.json')))
F = SPEC['front']
SHOULDER, ELBOW, WRIST, HIP, KNEE, ANKLE = (tuple(F[k]) for k in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'))
THIGH = math.hypot(KNEE[0]-HIP[0], KNEE[1]-HIP[1]); SHIN = math.hypot(ANKLE[0]-KNEE[0], ANKLE[1]-KNEE[1])
UPPER = math.hypot(ELBOW[0]-SHOULDER[0], ELBOW[1]-SHOULDER[1]); FORE = math.hypot(WRIST[0]-ELBOW[0], WRIST[1]-ELBOW[1])
NECK_UP = SPEC['neck_up']
ANKLE_H = SPEC['ankle_h']          # ankle joint above the sole
SCALE = -ANKLE[1]/0.259            # motion files were authored for a 0.259 H leg: their lengths are rescaled to this body
LENGTHS = ('hip_height', 'sway_to_right', 'air', 'height', 'shift_to_right', 'foot_z_r', 'foot_z_l', 'foot_lift_r', 'foot_lift_l', 'foot_in_r', 'foot_in_l')

def ik(hip, ankle):
    """two-bone IK in 3D (x side, y up, z toward the face). The knee bends along +z only."""
    d = ankle-hip; D = float(np.linalg.norm(d))
    if D > THIGH+SHIN+1e-9: raise ValueError('foot target out of reach by %.5f H' % (D-THIGH-SHIN))
    u = d/D; a = (THIGH**2-SHIN**2+D*D)/(2*D); h = math.sqrt(max(THIGH**2-a*a, 0.0))
    n = np.array([0.0, 0.0, 1.0]); n -= u*np.dot(n, u); n /= np.linalg.norm(n)
    return hip+u*a+n*h

# every value a motion may animate. A motion file lists only what it needs; the rest stays at rest.
BODY = dict(hip_height=0.2565, sway_to_right=0.0, roll_deg=0.0, air=0.0, height=0.0, tilt_deg=0.0, shift_to_right=0.0, head_tilt_deg=0.0)
LEG = dict(foot_z=0.0, foot_lift=0.0, foot_in=0.0)
ARM = dict(swing_deg=0.0, flex_deg=0.0, sway_deg=0.0, raise_deg=0.0, bend_deg=0.0)

def channels(motion, p):
    """sample a motion at phase p -> flat dict of numbers (this is also what transitions blend)"""
    def get(group, name, default, q):
        track = motion.get(group, {}).get(name)
        return default if track is None else sample(track, q)
    c = {n: get('body', n, d, p) for n, d in BODY.items()}
    for side in 'rl':
        q = p+motion.get('offset', {}).get(side, 0.0)
        for group, table in (('leg', LEG), ('arm', ARM)):
            for n, d in table.items():
                c[n+'_'+side] = get(group, side+'_'+n, get(group, n, d, q), q)
    for k in LENGTHS: c[k] *= SCALE
    return c

def blend(a, b, u, height_lead=1.0):
    """transition between two sampled poses, u 0..1, no velocity jump at either end"""
    ease = lambda x: (lambda x: x*x*x*(x*(6*x-15)+10))(min(max(x, 0.0), 1.0))
    w = ease(u); out = {k: a[k]*(1-w)+b[k]*w for k in a}
    # height_lead > 1: rise before tilting on take-off, finish tilting before coming down
    for k in ('height', 'root_height'):
        if k in a:
            h = ease(u*height_lead) if b[k] > a[k] else ease(1-(1-u)*height_lead)
            out[k] = a[k]*(1-h)+b[k]*h
    return out

def placed(motion, p):
    """channels with the pelvis height filled in, so a ground pose can be blended with a flying one"""
    c = channels(motion, p)
    if motion.get('ground', True): c['height'] = c['hip_height']+ANKLE_H+c['air']
    return c

def pose(motion, view, p):
    return build(channels(motion, p), view, motion.get('ground', True))

def build(c, view, ground=True):
    """joint positions in H units, y up from the ground, x in screen direction, z toward the character's face."""
    rs = RIGHT_SIGN[view]
    air = c['air']
    hh = c['hip_height']+ANKLE_H+air
    cx = rs*c['sway_to_right']
    roll = math.radians(rs*c['roll_deg'])
    co, si = math.cos(roll), math.sin(roll)
    torso = lambda x, y: np.array([cx+co*x-si*y, hh+si*x+co*y, 0.0])
    J = {'pelvis': torso(0, 0), 'neck': torso(0, NECK_UP)}
    info = {'roll': math.degrees(roll), 'foot_z': {}, 'lift': {}, 'arm_z': {}}
    for side, sign in (('r', rs), ('l', -rs)):
        hip = torso(sign*HIP[0], 0)
        z = c['foot_z_'+side]; lift = c['foot_lift_'+side]+air
        ankle = np.array([sign*(ANKLE[0]-c['foot_in_'+side]), ANKLE_H+lift, z])
        J['hip_'+side], J['knee_'+side], J['ankle_'+side] = hip, ik(hip, ankle), ankle
        swing = math.radians(c['swing_deg_'+side])
        flex = math.radians(c['flex_deg_'+side])
        sway = math.radians(c['sway_deg_'+side])
        up = math.radians(c['raise_deg_'+side]); bend = math.radians(c['bend_deg_'+side])
        sh = torso(sign*SHOULDER[0], SHOULDER[1])
        def bone(a, b, ang, extra):
            # screen direction = rest angle + sway + raise; the forward/back swing only shortens it
            dx, dy = sign*(b[0]-a[0]), b[1]-a[1]; L = math.hypot(dx, dy)
            th = math.atan2(dx, dy)+sign*sway*0.8-sign*extra
            return np.array([L*math.sin(th)*math.cos(ang), L*math.cos(th)*math.cos(ang), L*math.sin(ang)])
        el = sh+bone(SHOULDER, ELBOW, swing, up)
        wr = el+bone(ELBOW, WRIST, swing+flex, up+bend)
        J['shoulder_'+side], J['elbow_'+side], J['wrist_'+side] = sh, el, wr
        info['foot_z'][side] = z; info['lift'][side] = lift; info['arm_z'][side] = float(wr[2])
    # whole-body tilt and placement (flight). Rotation is rigid, so no piece changes length because of it.
    tilt = math.radians(rs*c['tilt_deg']); info['tilt'] = math.degrees(tilt)
    info['head_tilt'] = rs*c['head_tilt_deg']; info['free'] = (not ground) or abs(tilt) > 1e-9
    if info['free']:
        pelvis = J['pelvis'].copy(); ct, st = math.cos(tilt), math.sin(tilt)
        at = np.array([pelvis[0]+rs*c['shift_to_right'], pelvis[1] if ground else c['height'], 0.0])
        for k, v in J.items():
            d = v-pelvis
            J[k] = at+np.array([ct*d[0]-st*d[1], st*d[0]+ct*d[1], v[2]])
    return J, info

def two_dof(a, b, rest_len):
    """screen angle (deg, 0 = straight down, + toward screen right) and length scale of bone a->b"""
    dx, dy = b[0]-a[0], a[1]-b[1]
    return math.degrees(math.atan2(dx, dy)), math.hypot(dx, dy)/rest_len
