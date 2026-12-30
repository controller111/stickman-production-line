"""Rule 11 as a gate: her facing and her travel must agree, measured on the delivered file.

For every frame of a walk segment it measures two things from pixels, never from the render
timeline:
  travel  - the horizontal motion of her body, from the centroid of her skin pixels
            (her face and hands are the only orange in these sets)
  facing  - the side her face points to, from the horizontal order of her face and her hair
            (the ponytail is behind the face, so the face is the side the hair is NOT on)
Then it reports the median of each and fails (exit 1) when their signs differ, or when she
does not actually travel.

usage:
  python3 tools/checks/walk_direction.py --file /downloads/x.mp4 --shots shots.txt
shots.txt, one segment per line:  shot t_in dur [expected_facing]
"""
import argparse, sys
import cv2, numpy as np


def her_pixels(bgr):
    """skin (orange) and hair (dark auburn) masks; both are absent from these sets.
    The dark half of the film drops her luma by half, so the thresholds fall back once."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    skin = ((h >= 8) & (h <= 28) & (s >= 110) & (v >= 150)).astype(np.uint8)
    if skin.sum() < 400:
        skin = ((h >= 6) & (h <= 30) & (s >= 70) & (v >= 70)).astype(np.uint8)
    hair = ((h >= 0) & (h <= 14) & (s >= 90) & (v >= 40) & (v <= 150)).astype(np.uint8)
    return skin, hair


def measure(bgr):
    skin, hair = her_pixels(bgr)
    k = np.ones((5, 5), np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k)
    hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN, k)
    if skin.sum() < 400:
        return None
    ys, xs = np.nonzero(skin)
    face_cx = float(xs.mean())
    body_cx = face_cx
    facing = None
    if hair.sum() >= 300:
        ys2, xs2 = np.nonzero(hair)
        hair_cx = float(xs2.mean())
        # hair sits on the back of the head: face points away from it
        facing = 1.0 if face_cx > hair_cx else -1.0
    return dict(body_cx=body_cx, face_cx=face_cx, facing=facing, skin=int(skin.sum()))


def scan(path):
    """one pass over the delivered file: her position and facing in every frame"""
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(measure(f))
    cap.release()
    return out


def check(frames, shot, t_in, dur, expect=None):
    a = int(round(t_in * 24))
    b = a + int(round(dur * 24))
    rows = [m for m in frames[a:b] if m]
    if len(rows) < 4:
        return dict(shot=shot, ok=False, why='she was not measurable in this segment (%d frames)' % len(rows))
    cx = np.array([r['body_cx'] for r in rows])
    dx = np.diff(cx)
    travel = float(cx[-1] - cx[0])
    facings = [r['facing'] for r in rows if r['facing'] is not None]
    facing = float(np.median(facings)) if facings else None
    move = float(np.median(dx))
    ok = True
    why = []
    if abs(travel) < 8.0:
        ok = False
        why.append('she does not travel (net %.1f px)' % travel)
    if facing is None:
        ok = False
        why.append('her facing could not be read from the hair')
    else:
        if np.sign(move) != np.sign(travel):
            ok = False
            why.append('her body moves %+.0f px but the frame-to-frame motion is %+.1f px' % (travel, move))
        if np.sign(travel) != facing:
            ok = False
            why.append('she travels %+.0f px but faces %s' % (travel, 'right' if facing > 0 else 'left'))
        if expect is not None and facing != expect:
            ok = False
            why.append('facing is %s, the shot list says %s' % (
                'right' if facing > 0 else 'left', 'right' if expect > 0 else 'left'))
    return dict(shot=shot, ok=ok, travel=travel, per_frame=move,
                facing=None if facing is None else ('right' if facing > 0 else 'left'),
                why='; '.join(why) or 'travel and facing agree')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file', required=True)
    ap.add_argument('--shots', required=True)
    a = ap.parse_args()
    frames = scan(a.file)
    bad = 0
    for line in open(a.shots):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        p = line.split()
        shot, t_in, dur = int(p[0]), float(p[1]), float(p[2])
        expect = float(p[3]) if len(p) > 3 else None
        r = check(frames, shot, t_in, dur, expect)
        print('shot %2d  %-6s  travel %+7.1f px  frame-to-frame %+6.2f  facing %-5s  %s' % (
            r['shot'], 'PASS' if r['ok'] else 'FAIL',
            r.get('travel', 0.0), r.get('per_frame', 0.0), r.get('facing'), r['why']))
        bad += 0 if r['ok'] else 1
    print('---')
    if bad:
        print('%d walk segment(s) FAILED the direction gate' % bad)
        sys.exit(1)
    print('every walk segment passed: she travels the way she faces')


if __name__ == '__main__':
    main()
