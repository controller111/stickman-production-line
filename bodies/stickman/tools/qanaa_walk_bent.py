#!/usr/bin/env python3
"""A bent-knee walk, built beside the current walk without touching any motion file.

The current side walk is angle-keyed: thigh / shin / foot per leg. This module samples it, adds two
offsets of its own, and runs the engine's own forward kinematics (pose._fk) on the result:

  * knee flex on the leg that has just landed (weight absorption) and again in mid swing,
  * heel lift on the back leg before toe-off.

Feet are grounded here, not in pose.side, so an intentional heel lift is not flattened away; a foot
whose own angle is small is still levelled like the engine does it.

    python tools/qanaa_walk_bent.py --test   -> out/qanaa/bent_test.png   six phases, one strip
    python tools/qanaa_walk_bent.py          -> out/qanaa/girl_walk_bent.mp4
"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from stickman import motion as M, pose

KNEE = 24.0        # degrees of extra knee flex
HEEL = 24.0        # degrees of heel lift on the back leg
CONTACT = {'n': 0.22, 'f': 0.78}     # motion stance phases


def bump(q, c, w):
    """0..1 raised bump centred on phase c, width w, wrapping over one cycle"""
    d = (q - c) % 1.0
    if d > 0.5:
        d -= 1.0
    x = d / (w / 2.0)
    return 0.0 if abs(x) >= 1 else 0.5 * (1 + math.cos(math.pi * x))


def pose_bent(mot, p, knee=KNEE, heel=HEEL):
    S = mot['side']
    c = {j: M.sample(t, p) for j, t in S['joints'].items()}
    for leg, ph in CONTACT.items():
        q = (p - ph) % 1.0
        c['shin_' + leg] -= knee * (bump(q, 0.09, 0.34) + 0.45 * bump(q, 0.70, 0.30))
        c['foot_' + leg] -= heel * bump(q, 0.28, 0.20)
    O = pose._fk(c, np.array([0.0, 0.0]))
    low = {t: O['ankle_' + t][1] + pose.shoe_low(O['foot_' + t]) for t in 'ab'}
    floor = min(low.values())
    for t in 'ab':
        if abs(O['foot_' + t]) < 12.0:
            u = min(max((0.018 - (low[t] - floor)) / 0.012, 0), 1)
            O['foot_' + t] *= 1 - u * u * (3 - 2 * u)
    lift = -floor
    return pose._fk_shift(O, np.array([0.0, lift]))


def main():
    if '--test' in sys.argv:
        import cv2
        mot = M.load('walk_slow')
        tiles = []
        for i in range(6):
            p = i / 6.0
            a = pose.at(mot, 'side', p)
            b = pose_bent(mot, p)
            for O in (a, b):
                tiles.append(_strip(O))
        grid = np.vstack([np.hstack(tiles[0:6]), np.hstack(tiles[6:12])])
        out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out', 'qanaa', 'bent_test.png')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, grid)
        print('wrote', out, grid.shape)
        return
    print('use --test, or run tools/qanaa_walk_final.py for the video')


def _strip(O, w=200, h=340):
    """a side skeleton drawn straight from the joints, for a fast look at the legs"""
    import cv2
    img = np.full((h, w, 3), 255, np.uint8)
    K = 520.0
    ox, oy = w * 0.45, h - 30
    P = lambda v: (int(ox + v[0] * K), int(oy - v[1] * K))
    for t in 'ab':
        cv2.line(img, P(O['hip_' + t]), P(O['knee_' + t]), (60, 60, 60), 3)
        cv2.line(img, P(O['knee_' + t]), P(O['ankle_' + t]), (60, 60, 60), 3)
        ang = math.radians(O['foot_' + t])
        toe = O['ankle_' + t] + np.array([math.sin(ang) * 0.09, -math.cos(ang) * 0.09])
        cv2.line(img, P(O['ankle_' + t]), P(toe), (200, 60, 60), 3)
        cv2.circle(img, P(O['knee_' + t]), 5, (0, 140, 255), -1)
    cv2.line(img, P(O['pelvis']), P(O['neck']), (60, 60, 60), 3)
    return img


if __name__ == '__main__':
    main()
