"""Acceptance conditions. Pixel conditions are measured on the DRAWN pixels of every video frame."""
import numpy as np
from . import front_back as fb, solve

LIMIT = dict(bob_pct=4.0, arm_deg=3.0, knee_H=0.01, upper_arm_scale=0.60)
G = fb.GROUND-fb.Y0

def bottom(layer):
    rows = np.nonzero((layer[..., 3] >= 128).any(1))[0]
    return int(rows.max())+1
def columns(layers, x0=fb.X0):
    c = np.nonzero(np.any([(l[..., 3] >= 128).any(0) for l in layers], 0))[0]
    return c.min()+x0, c.max()+1+x0

def measure(view, mot):
    V = fb.View(view); n = int(round(mot['video_s']*mot['fps']))
    rs = solve.RIGHT_SIGN[view]
    rest = {'upper_arm': np.degrees(np.arctan2(0.0345, 0.124)), 'forearm': np.degrees(np.arctan2(0.012, 0.118))}
    planted, both_air, margin, float_gap, pelvis, arm_dev, knee, uarm, scales, opp = [], 0, [], [], [], [], [], [], [], []
    lifts = []
    a0, a1 = mot['stance']
    for f in range(n):
        p = f/mot['fps']/mot['period_s']
        fig, legs, m = V.figure(mot, p)
        J, info, scr = m['J'], m['info'], m['scr']
        gaps = []
        for s, sign in (('r', rs), ('l', -rs)):
            gap = G-bottom(legs[s][2]); gaps.append(gap)
            if a0 <= (p+mot['offset'][s]) % 1.0 <= a1: planted.append(abs(gap))
            lo, hi = columns(legs[s]); mid = scr['pelvis'][0]
            margin.append(mid-hi if sign < 0 else lo-mid)
            k = (scr['knee_'+s][0]-scr['hip_'+s][0])/fb.HPX-sign*(solve.KNEE[0]-solve.HIP[0])
            knee.append(abs(k))
            for b in ('upper_arm', 'forearm'):
                arm_dev.append(abs(m['angle'][b+'_'+s]-sign*rest[b]))
            uarm.append(m['scale']['upper_arm_'+s])
            opp.append((info['arm_z'][s], info['foot_z'][s]))
        both_air += all(g > 0 for g in gaps)
        float_gap.append(abs(G-bottom(fig))); lifts.append(max(info['lift'].values()))
        pelvis.append(J['pelvis'][1]); scales.append(m['scale'])
    hard = {'1_reach': int(np.argmin(pelvis)), '2_swing': int(np.argmax(lifts)),
            '3_arm': int(np.argmin([min(k['forearm_r'], k['forearm_l']) for k in scales]))}
    z = np.array(opp); strong = (np.abs(z[:, 1]) > 0.04)
    res = {
        '1_planted_foot_gap_px': max(planted),
        '2_frames_both_feet_off': int(both_air),
        '3_min_leg_to_midline_px': float(min(margin)),
        '4_float_gap_px': max(float_gap),
        '5_bob_pct_H': float(np.ptp(pelvis)*100),
        '6_arm_angle_max_deg': float(max(arm_dev)),
        '6_arm_opposite_to_leg_pct': float(np.mean(z[strong, 0]*z[strong, 1] < 0)*100),
        '7_knee_lateral_max_H': float(max(knee)),
        '8_upper_arm_min_scale': float(min(uarm)),
        'info_min_scale': {k: float(min(s[k] for s in scales)) for k in scales[0]},
        'frames': n, 'hard_frames': hard,
    }
    return res

def verdicts(r):
    return {
        '1_planted_foot_gap_px': r['1_planted_foot_gap_px'] == 0,
        '2_frames_both_feet_off': r['2_frames_both_feet_off'] == 0,
        '3_min_leg_to_midline_px': r['3_min_leg_to_midline_px'] > 0,
        '4_float_gap_px': r['4_float_gap_px'] == 0,
        '5_bob_pct_H': 0 < r['5_bob_pct_H'] <= LIMIT['bob_pct'],
        '6_arm_angle_max_deg': r['6_arm_angle_max_deg'] <= LIMIT['arm_deg'],
        '6_arm_opposite_to_leg_pct': r['6_arm_opposite_to_leg_pct'] >= 95,
        '7_knee_lateral_max_H': r['7_knee_lateral_max_H'] <= LIMIT['knee_H'],
        '8_upper_arm_min_scale': r['8_upper_arm_min_scale'] >= LIMIT['upper_arm_scale'],
    }


# ---------------------------------------------------------------- jump and flight
from . import motion as M

def _clipped(fig):
    return int(max(fig[0, :, 3].max(), fig[-1, :, 3].max(), fig[:, 0, 3].max(), fig[:, -1, 3].max()) > 8)

def _step(a, b):
    """largest movement of any joint between two poses, in screen pixels"""
    return max(float(np.linalg.norm(a[k][:2]-b[k][:2])) for k in a)*fb.HPX

def measure_jump(view, mot):
    V = fb.View(view); n = mot['frames']; area = mot['area']; g = fb.GROUND-area[1]; sign_r = solve.RIGHT_SIGN[view]
    air0, air1 = mot['airborne_frames']; frames = []
    for f in range(n):
        fig, legs, m = V.figure(mot, f/n)
        gaps = [g-bottom(legs[s][2]) for s in 'rl']
        knee, margin = [], []
        for s, sign in (('r', sign_r), ('l', -sign_r)):
            knee.append(abs((m['scr']['knee_'+s][0]-m['scr']['hip_'+s][0])/fb.HPX-sign*(solve.KNEE[0]-solve.HIP[0])))
            lo, hi = columns(legs[s], area[0]); mid = m['scr']['pelvis'][0]
            margin.append(mid-hi if sign < 0 else lo-mid)
        frames.append(dict(gaps=gaps, below=max(0, bottom(fig)-g), float_=g-bottom(fig), knee=max(knee), margin=min(margin),
                           scale=m['scale'], clip=_clipped(fig), J=m['J'], z=m['info']['arm_z']['r']))
    air = [f for f, d in enumerate(frames) if min(d['gaps']) > 0]
    ground = [d for f, d in enumerate(frames) if not air0 <= f <= air1]
    wrist = [d['J']['wrist_r'][1]-d['J']['pelvis'][1] for d in frames]
    crouch = mot['phases']['crouch'][1]
    return {
        'airborne_frames_measured': [air[0], air[-1]] if air and air == list(range(air[0], air[-1]+1)) else air,
        'ground_frames_max_foot_gap_px': int(max(abs(x) for d in ground for x in d['gaps'])),
        'ground_frames_float_px': int(max(abs(d['float_']) for d in ground)),
        'takeoff_frame_gap_px': int(max(map(abs, frames[mot['takeoff_frame']]['gaps']))),
        'landing_frame_gap_px': int(max(map(abs, frames[mot['landing_frame']]['gaps']))),
        'shoe_below_ground_px': int(max(d['below'] for d in frames)),
        'knee_lateral_max_H': float(max(d['knee'] for d in frames)),
        'upper_arm_min_scale': float(min(d['scale'][k] for d in frames for k in ('upper_arm_r', 'upper_arm_l'))),
        'any_piece_min_scale': float(min(min(d['scale'].values()) for d in frames)),
        'min_leg_to_midline_px': float(min(d['margin'] for d in frames)),
        'frames_clipped': int(sum(d['clip'] for d in frames)),
        'arm_back_at_crouch_z_H': float(frames[crouch]['z']),
        'wrist_rise_H': float(max(wrist)-wrist[0]),
        'apex_height_H': float(max(d['J']['pelvis'][1] for d in frames)-frames[0]['J']['pelvis'][1]),
        'max_joint_step_px': max(_step(frames[i]['J'], frames[(i+1) % n]['J']) for i in range(n)),
    }

def verdict_jump(r, mot):
    return {
        'airborne_frames_measured': r['airborne_frames_measured'] == mot['airborne_frames'],
        'ground_frames_max_foot_gap_px': r['ground_frames_max_foot_gap_px'] == 0,
        'ground_frames_float_px': r['ground_frames_float_px'] == 0,
        'takeoff_frame_gap_px': r['takeoff_frame_gap_px'] == 0,
        'landing_frame_gap_px': r['landing_frame_gap_px'] == 0,
        'shoe_below_ground_px': r['shoe_below_ground_px'] == 0,
        'knee_lateral_max_H': r['knee_lateral_max_H'] <= LIMIT['knee_H'],
        'upper_arm_min_scale': r['upper_arm_min_scale'] >= LIMIT['upper_arm_scale'],
        'any_piece_min_scale': r['any_piece_min_scale'] >= 0.55,
        'min_leg_to_midline_px': r['min_leg_to_midline_px'] > 0,
        'frames_clipped': r['frames_clipped'] == 0,
        'arm_back_at_crouch_z_H': r['arm_back_at_crouch_z_H'] < -0.05,
        'wrist_rise_H': r['wrist_rise_H'] > 0.15,
    }

TRANSITION_STEP_PX = 45.0      # a joint may not move more than this in one frame

def measure_flight(view, mot):
    V = fb.View(view); n = mot['frames']; g = fb.GROUND-mot['area'][1]
    clear, scales, upper, clip, J, behind = [], [], [], 0, [], []
    for f in range(n):
        fig, _, m = V.figure(mot, f/n)
        clear.append(g-bottom(fig)); clip += _clipped(fig); J.append(m['J'])
        scales.append(min(m['scale'].values())); upper.append(min(m['scale']['upper_arm_r'], m['scale']['upper_arm_l']))
        ahead = (m['J']['neck']-m['J']['pelvis'])[:2]; feet = ((m['J']['ankle_r']+m['J']['ankle_l'])/2-m['J']['pelvis'])[:2]
        behind.append(float(np.dot(ahead, feet)) < 0)
    steps = [_step(J[i], J[(i+1) % n]) for i in range(n)]
    stand = M.load('jump'); a, b = solve.placed(stand, 0.0), solve.placed(mot, 0.0)
    t = int(round(mot['transition_s']*mot['fps'])); tsteps, tclear, ends = [], [], 0.0
    for src, dst in ((a, b), (b, a)):
        seq = []
        for i in range(t+1):
            fig, _, m = V.figure(mot, 0.0, ch=solve.blend(src, dst, i/t, mot['height_lead']))
            seq.append(m['J']); tclear.append(g-bottom(fig))
        tsteps += [_step(seq[i], seq[i+1]) for i in range(t)]
        for c, got in ((src, seq[0]), (dst, seq[-1])):
            ends = max(ends, _step(got, solve.build(c, view, False)[0]))
    ref = solve.pose(stand, view, 0.0)[0]
    ends = max(ends, _step(ref, solve.build(a, view, False)[0]))
    return {
        'min_ground_clearance_px': int(min(clear)), 'any_piece_min_scale': float(min(scales)),
        'upper_arm_min_scale': float(min(upper)), 'frames_clipped': int(clip),
        'body_tilt_min_deg': float(min(abs(mot_tilt) for mot_tilt in (M.sample(mot['body']['tilt_deg'], f/n) for f in range(n)))),
        'legs_trailing_pct': float(np.mean(behind)*100),
        'max_joint_step_px': max(steps), 'loop_seam_step_px': steps[-1],
        'transition_max_step_px': max(tsteps), 'transition_endpoint_error_px': ends,
        'transition_shoe_below_ground_px': int(max(0, -min(tclear))),
    }

def measure_flight_side(mot):
    from . import side
    _, body = side.build(); n = mot['frames']; g = fb.GROUND
    pts = lambda T: {k: np.array([v[1][0], -v[1][1]])/726.0 for k, v in T.items()}
    clear, clip, J = [], 0, []
    for f in range(n):
        c = side.channels(mot, f/n); fig = side.figure(body, mot, c)
        clear.append(g-bottom(fig)); clip += _clipped(fig); J.append(pts(side.transforms(body, c)))
    steps = [_step(J[i], J[(i+1) % n]) for i in range(n)]
    a, b = side.rest_channels(body), side.channels(mot, 0.0); t = int(round(mot['transition_s']*mot['fps']))
    tsteps, tclear = [], []
    for src, dst in ((a, b), (b, a)):
        seq = []
        for i in range(t+1):
            c = solve.blend(src, dst, i/t, mot['height_lead']); seq.append(pts(side.transforms(body, c)))
            tclear.append(g-bottom(side.figure(body, mot, c)))
        tsteps += [_step(seq[i], seq[i+1]) for i in range(t)]
    return {
        'min_ground_clearance_px': int(min(clear)), 'any_piece_min_scale': 1.0, 'frames_clipped': int(clip),
        'body_tilt_min_deg': float(min(abs(M.sample(mot['side']['joints']['torso'], f/n)) for f in range(n))),
        'max_joint_step_px': max(steps), 'loop_seam_step_px': steps[-1],
        'transition_max_step_px': max(tsteps),
        'transition_shoe_below_ground_px': int(max(0, -min(tclear))),
    }

def verdict_flight(r):
    rules = {
        'min_ground_clearance_px': lambda v: v > 20, 'any_piece_min_scale': lambda v: v >= 0.55,
        'upper_arm_min_scale': lambda v: v >= LIMIT['upper_arm_scale'], 'frames_clipped': lambda v: v == 0,
        'body_tilt_min_deg': lambda v: v >= 45, 'legs_trailing_pct': lambda v: v == 100,
        'loop_seam_step_px': lambda v: v <= 6, 'transition_max_step_px': lambda v: v <= TRANSITION_STEP_PX,
        'transition_endpoint_error_px': lambda v: v < 1e-6, 'transition_shoe_below_ground_px': lambda v: v == 0,
    }
    return {k: bool(rules[k](v)) for k, v in r.items() if k in rules}
