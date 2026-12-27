"""Numbers for run, sit and walk_slow."""
import numpy as np
from . import side, motion, front_back as fb
from masterbody import walk

def side_measure(body, name, n=None):
    m = motion.load(name); H = walk.WORLD_H; fps = m['fps']
    n = n or int(round(m['period_s']*fps))
    gap, hip, lean, ankle = [], [], [], {'n': [], 'f': []}
    for f in range(n):
        c = side.channels(m, f/fps/m['period_s'], body); T = side.transforms(body, c, m['side'].get('level_soles', False))
        gap.append([-walk.shoe_bottom(body, T, s)/H for s in 'nf'])        # + = above the ground
        hip.append((T['torso'][1][0]/H, -T['torso'][1][1]/H)); lean.append(-c['torso'])
        for s in 'nf': ankle[s].append(T['foot_'+s][1][0]/H)
    gap = np.array(gap)
    r = {'frames': n, 'period_s': m['period_s'], 'speed_H_per_s': m.get('speed_H_per_s', 0.0),
         'speed_px_s_at_h320': m.get('speed_H_per_s', 0.0)*320, 'max_below_ground_H': float(max(0.0, -gap.min())),
         'hip_range_H': float(np.ptp([h[1] for h in hip])), 'lean_deg_min': float(min(lean)), 'lean_deg_max': float(max(lean))}
    on = gap < 0.002
    r['frames_both_feet_off'] = int((~on).all(1).sum()); r['frames_in_contact'] = int(on.any(1).sum())
    slide = 0.0                                                     # planted foot vs the scrolling ground, px at h=320
    for i, s in enumerate('nf'):
        for f in range(n-1):
            if on[f, i] and on[f+1, i]:
                slide = max(slide, abs(ankle[s][f+1]-ankle[s][f]+r['speed_H_per_s']/fps)*320)
    r['max_planted_slide_px_h320'] = float(slide)
    if name == 'run':
        a, b = m['contact_phase']; r['contact_s'] = (b-a)*m['period_s']; r['flight_s'] = (0.5-(b-a))*m['period_s']
    if name == 'sit':
        s0, s1 = m['phases']['seated']; seated = np.array(hip[s0:s1+1])
        r['seated_hip_drift_H'] = float(np.ptp(seated, axis=0).max()); r['seat_surface_H'] = m['seat']['surface_height_H']
        r['feet_drift_H'] = float(max(np.ptp(ankle['n']), np.ptp(ankle['f'])))
    return r

def front_measure(name, view):
    m = motion.load(name); V = fb.View(view); fps = m['fps']; n = int(round(m['period_s']*fps)); g = fb.GROUND-fb.Y0
    low = lambda l: int(np.nonzero((l[..., 3] >= 128).any(1))[0].max())+1
    below, off, sc = 0, 0, 1.0
    for f in range(n):
        _, legs, met = V.figure(m, f/fps/m['period_s'])
        gaps = [g-low(legs[s][2]) for s in 'rl']
        below = max(below, -min(gaps)); off += all(x > 0 for x in gaps); sc = min(sc, min(met['scale'].values()))
    return {'frames': n, 'max_below_ground_px': int(below), 'frames_both_feet_off': int(off), 'min_piece_scale': float(sc)}
