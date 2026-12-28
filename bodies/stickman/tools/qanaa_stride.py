#!/usr/bin/env python3
"""The stride a motion file actually walks at, measured off its own planted foot.

run.py lays the side walk on the ground with a fixed 0.4185 H per cycle. That number was authored
for the body the motion files were written for (a 0.259 H leg); this body's leg is 0.288 H and
solve.py already rescales every length channel by 1.112, but the travel constant was never rescaled
with them. So the planted foot slides about 0.045 H, some 40 px at her size, every cycle.

This module measures the stride instead of assuming it, and writes it to motions/_stride.json - a
new sidecar, so no existing motion file is edited. Callers that travel should read the table.

    python tools/qanaa_stride.py            # measure every travelling motion, write the table
    python tools/qanaa_stride.py walk_slow  # print one
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from stickman import pose, motion, solve

TABLE = os.path.join(ROOT, 'motions', '_stride.json')
LEGACY = 0.4185           # run.py's constant: the pre-rescale body's stride


def stride_of(name, n=720):
    """H per cycle, from the planted foot: the x it lands on minus the x it leaves from"""
    mot = motion.load(name)
    if 'side' not in mot:
        return None
    best = None
    for foot in 'ab':
        xs = []
        for i in range(n):
            O = pose.at(mot, 'side', i / float(n))
            sole = O['ankle_' + foot][1] + pose.shoe_low(O['foot_' + foot])
            other = 'b' if foot == 'a' else 'a'
            sole_o = O['ankle_' + other][1] + pose.shoe_low(O['foot_' + other])
            if sole <= sole_o + 1e-4:
                xs.append((i / float(n), O['ankle_' + foot][0]))
        if len(xs) < 4:
            continue
        runs, cur = [], [xs[0]]
        for a_, b_ in zip(xs, xs[1:]):
            if b_[0] - a_[0] < 3.0 / n:
                cur.append(b_)
            else:
                runs.append(cur); cur = [b_]
        runs.append(cur)
        r = max(runs, key=len)
        span = r[-1][0] - r[0][0]
        travel = r[0][1] - r[-1][1]
        if span > 0.2 and travel > 0:
            v = travel / span            # H per cycle
            if best is None or abs(v - LEGACY * solve.SCALE) < abs(best - LEGACY * solve.SCALE):
                best = v
    return best


def build(names=None):
    names = names or ['walk', 'walk_slow', 'run', 'jump', 'flight', 'sit', 'sit_floor', 'sit_floor_v2']
    out = {'_comment': 'stride in H per cycle, measured off each motion file planted foot; '
                       'run.py uses %.4f, which is the pre-rescale body (x solve.SCALE %.4f = %.4f)'
                       % (LEGACY, solve.SCALE, LEGACY * solve.SCALE),
           'solve_scale': solve.SCALE, 'legacy_constant': LEGACY,
           'legacy_corrected': LEGACY * solve.SCALE, 'stride': {}}
    for nm in names:
        try:
            v = stride_of(nm)
        except Exception as e:
            v = None
        if v:
            out['stride'][nm] = round(float(v), 4)
            print('%-14s %.4f H/cycle   (period %.4f s -> %.4f H/s)'
                  % (nm, v, motion.load(nm)['period_s'], v / motion.load(nm)['period_s']))
    json.dump(out, open(TABLE, 'w'), indent=1)
    print('\nwrote', TABLE)
    print('run.py constant %.4f H/cycle is %.1f%% off the measured walk_slow %.4f'
          % (LEGACY, 100 * (LEGACY / out['stride'].get('walk_slow', LEGACY) - 1), out['stride'].get('walk_slow', 0)))
    return out


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] != 'build':
        print(stride_of(sys.argv[1]))
    else:
        build()
