#!/usr/bin/env python3
"""The announcer's shout, moved not redrawn.

Plate 16 has his mouth already wide open. The accepted recipe for beat 1 (clear his wedge back to
skin and draw a mouth there) would erase the shout, so nothing is redrawn here: his own lower jaw
and the bottom edge of his own mouth are pushed down on the narration's envelope, tapering to zero
at the top edge of the mouth and at the cheeks, so the interior he drew is never touched.

    python tools/qanaa_jaw.py --plate 16 --start 39.6667 --dur 6.9583 --move in
"""
import os, sys, argparse, subprocess
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qanaa_living_still as L

# his mouth on plate 16, measured off the plate: the dark shape he drew, and the chin under it
MOUTH = (910, 511, 1029, 590)
REGION = (890, 498, 1050, 600)      # x0, y0, x1, y1: his mouth, and the chin line is the floor
JAW = 10.0                          # px of jaw drop at full voice, plate scale
FPS, OW, OH = L.FPS, L.OW, L.OH


def weights(shape):
    x0, y0, x1, y1 = REGION
    H, W = shape
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    my0, my1 = MOUTH[1], MOUTH[3]
    # vertical: nothing at the top edge of his mouth, full at its bottom, back to nothing at the neck
    up = np.clip((Y - my0) / float(my1 - my0), 0.0, 1.0)
    down = np.clip((REGION[3] - Y) / float(REGION[3] - my1), 0.0, 1.0)
    wy = up * down
    # horizontal: full over the mouth, nothing at the cheeks
    mx0, mx1 = MOUTH[0], MOUTH[2]
    wx = np.clip((X - x0) / float(mx0 - x0), 0.0, 1.0) * np.clip((x1 - X) / float(x1 - mx1), 0.0, 1.0)
    w = (wx * wy)
    w = w * w * (3 - 2 * w)
    w[(Y < y0) | (Y > y1) | (X < x0) | (X > x1)] = 0.0
    return w.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', type=int, default=16)
    ap.add_argument('--start', type=float, default=39.6666667)
    ap.add_argument('--dur', type=float, default=6.9583333)
    ap.add_argument('--move', default='in')
    ap.add_argument('--cx', type=float, default=0.5)
    ap.add_argument('--cy', type=float, default=0.5)
    ap.add_argument('--jaw', type=float, default=JAW)
    ap.add_argument('--name', default=None)
    ap.add_argument('--no-audio', action='store_true')
    a = ap.parse_args()

    ref = Image.open(os.path.join(L.PL, 'reference', '%02d.webp' % a.plate)).convert('RGB')
    arr = np.asarray(ref)
    w = weights(arr.shape[:2])
    x0, y0, x1, y1 = REGION
    sub = arr[y0:y1, x0:x1]
    ws = w[y0:y1, x0:x1]
    Ys, Xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    env = L.envelope(a.start, a.start + a.dur)
    nf = len(env)
    print('plate %02d: mouth %s, %d frames, jaw up to %.1f px' % (a.plate, MOUTH, nf, a.jaw))

    def frame(i):
        d = a.jaw * float(env[min(i, len(env) - 1)])
        mapy = (Ys - d * ws) - y0
        mapx = (Xs - 0.0) - x0
        out = cv2.remap(sub, mapx.astype(np.float32), mapy.astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        fr = arr.copy()
        fr[y0:y1, x0:x1] = out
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
