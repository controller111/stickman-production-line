#!/usr/bin/env python3
"""The announcer's shout, moved not redrawn.

Plate 16 has his mouth already wide open. The accepted recipe for beat 1 (clear his wedge back to
skin and draw a mouth there) would erase the shout, so nothing is redrawn here:

  * his own jaw edge, the bottom outline of his mouth, is pushed down on the narration envelope,
    tapering to nothing at the top edge of his mouth and at the cheeks, with the chin line as its
    floor so the face's bottom edge is not bent;
  * the head itself is thrust down a couple of px on the same envelope, taken from the head's own
    silhouette (his plate against his clean plate) so the background never moves.

    python tools/qanaa_jaw.py --plate 16 --start 39.6667 --dur 6.9583 --move in --jaw 14 --thrust 4
"""
import os, sys, argparse, subprocess
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qanaa_living_still as L

# his mouth on plate 16, measured off the plate: the dark shape he drew
MOUTH = (910, 511, 1029, 590)
REGION = (890, 498, 1050, 600)      # x0, y0, x1, y1: his mouth, and the chin line is the floor
CHIN = 600                          # the face's own bottom edge: the jaw warp stops here
NOSE = 494                          # his nose line: the upper lip stops fading before it
NECK = 628                          # the head thrust has faded out by here
JAW = 21.0                          # px of jaw travel at full voice, plate scale (14 on screen)
THRUST = 6.0                        # px the head itself pushes down, plate scale (4 on screen)
UP = 10.5                           # px his upper lip edge rises, half the jaw and never more
FPS, OW, OH = L.FPS, L.OW, L.OH


def jaw_weights(shape):
    x0, y0, x1, y1 = REGION
    H, W = shape
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    my0, my1 = MOUTH[1], MOUTH[3]
    up = np.clip((Y - my0) / float(my1 - my0), 0.0, 1.0)
    down = np.clip((REGION[3] - Y) / float(REGION[3] - my1), 0.0, 1.0)
    wy = up * down
    mx0, mx1 = MOUTH[0], MOUTH[2]
    wx = np.clip((X - x0) / float(mx0 - x0), 0.0, 1.0) * np.clip((x1 - X) / float(x1 - mx1), 0.0, 1.0)
    w = wx * wy
    w = w * w * (3 - 2 * w)
    w[(Y < y0) | (Y > y1) | (X < x0) | (X > x1)] = 0.0
    return w.astype(np.float32)


def lip_weights(shape):
    """his upper lip edge: full at the top edge of his mouth, gone by his nose, so the gap under
    the nose narrows but can never close"""
    x0, y0, x1, y1 = REGION
    H, W = shape
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    my0 = MOUTH[1]
    w = np.clip((Y - (my0 - (my0 - NOSE))) / float(my0 - NOSE), 0.0, 1.0)   # 0 at the nose, 1 at his lip
    w = w * w * (3 - 2 * w)
    mx0, mx1 = MOUTH[0], MOUTH[2]
    wx = np.clip((X - x0) / float(mx0 - x0), 0.0, 1.0) * np.clip((x1 - X) / float(x1 - mx1), 0.0, 1.0)
    inside = np.clip((my0 + 18.0 - Y) / 18.0, 0.0, 1.0)      # gone 18 px into his mouth, so the jaw
    w = w * wx * inside                                     # edge keeps its own full travel
    w[(Y < NOSE) | (Y > MOUTH[3]) | (X < x0) | (X > x1)] = 0.0
    return w.astype(np.float32)


def head_weights(plate, clean):
    """his head only: his pixels against his clean plate, faded out through the neck"""
    a = plate.astype(np.int16)
    b = clean.astype(np.int16)
    if b.shape[:2] != a.shape[:2]:
        raise SystemExit('clean plate is a different size')
    diff = (np.abs(a - b).max(2) > 12).astype(np.uint8)
    m = cv2.dilate(diff, np.ones((21, 21), np.uint8))
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 7.0)
    H, W = a.shape[:2]
    Y = np.mgrid[0:H, 0:W][0].astype(np.float32)
    ramp = np.clip((NECK - Y) / float(NECK - CHIN), 0.0, 1.0)
    ramp = ramp * ramp * (3 - 2 * ramp)
    return (m * ramp).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', type=int, default=16)
    ap.add_argument('--start', type=float, default=39.6666667)
    ap.add_argument('--dur', type=float, default=6.9583333)
    ap.add_argument('--move', default='in')
    ap.add_argument('--cx', type=float, default=0.5)
    ap.add_argument('--cy', type=float, default=0.5)
    ap.add_argument('--jaw', type=float, default=JAW)
    ap.add_argument('--thrust', type=float, default=THRUST)
    ap.add_argument('--up', type=float, default=None)
    ap.add_argument('--name', default=None)
    ap.add_argument('--no-audio', action='store_true')
    a = ap.parse_args()

    ref = Image.open(os.path.join(L.PL, 'reference', '%02d.webp' % a.plate)).convert('RGB')
    arr = np.asarray(ref)
    clean = np.asarray(Image.open(os.path.join(L.PL, 'background_no_girl', '%02d.webp' % a.plate))
                       .convert('RGB'))
    jaw = jaw_weights(arr.shape[:2]) * a.jaw
    up = lip_weights(arr.shape[:2]) * (a.jaw / 2.0 if a.up is None else a.up)
    head = head_weights(arr, clean) * a.thrust
    env = L.envelope(a.start, a.start + a.dur)
    nf = len(env)
    print('plate %02d: mouth %s, jaw %.1f px, upper lip %.1f px, head thrust %.1f px, %d frames'
          % (a.plate, MOUTH, a.jaw, a.jaw / 2.0 if a.up is None else a.up, a.thrust, nf))

    Y, X = np.mgrid[0:arr.shape[0], 0:arr.shape[1]].astype(np.float32)

    def frame(i):
        d = float(env[min(i, len(env) - 1)])
        dy = Y - (jaw * d - up * d + head * d)
        fr = cv2.remap(arr, X, dy.astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
        im = Image.fromarray(fr)
        box = L.crop_for(i / max(1, nf - 1), a.move, a.cx, a.cy)
        return im.resize((OW, OH), Image.BICUBIC, box=tuple(int(round(v)) for v in box))

    name = a.name or ('jaw_plate%02d' % a.plate)
    os.makedirs(L.OUT, exist_ok=True)
    silent = os.path.join(L.OUT, name + '_silent.mp4')
    p = subprocess.Popen([L.FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (OW, OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                          '-pix_fmt', 'yuv420p', silent], stdin=subprocess.PIPE)
    for i in range(nf):
        p.stdin.write(np.asarray(frame(i), np.uint8).tobytes())
    p.stdin.close()
    p.wait()
    print('wrote', silent, nf, 'frames')
    if a.no_audio:
        return
    final = os.path.join(L.OUT, name + '.mp4')
    subprocess.run([L.FF, '-y', '-loglevel', 'error', '-ss', '%.4f' % a.start, '-t', '%.4f' % a.dur,
                    '-i', L.MASTER, '-i', silent, '-map', '1:v:0', '-map', '0:a:0',
                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', final], check=True)
    print('wrote', final)


if __name__ == '__main__':
    main()
