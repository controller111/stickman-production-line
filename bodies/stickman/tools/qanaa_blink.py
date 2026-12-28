#!/usr/bin/env python3
"""A blink on his plate: his own drawn eye squashed to a line and let back out.

Nothing is drawn. The eye he drew is compressed vertically toward its own centre for three frames,
so his black oval becomes his black line, and the skin around it closes over the rest.

    python tools/qanaa_blink.py --plate 8 --start 58.2083 --dur 9.375 --move in --blinks 47,168
"""
import os, sys, argparse, subprocess
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qanaa_living_still as L

FPS, OW, OH = L.FPS, L.OW, L.OH
# his two eyes on plate 08, measured off the plate
EYES = [(755, 318, 866, 514), (1046, 389, 1151, 578)]
# squash over eight frames: three of them a line
BLINK = [0.60, 0.20, 0.06, 0.06, 0.06, 0.22, 0.65, 1.0]


def eye_patch(plate, box):
    """his eye's own pixels, and his skin to fill where it was, sampled from the ring round it"""
    x0, y0, x1, y1 = box
    pad = 6
    X0, Y0, X1, Y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    crop = plate[Y0:Y1 + 1, X0:X1 + 1].copy()
    dark = (crop.max(2) < 70).astype(np.uint8)
    m = cv2.dilate(dark, np.ones((9, 9), np.uint8))
    filled = cv2.inpaint(crop, m, 7, cv2.INPAINT_TELEA)
    return crop, filled.astype(np.uint8), (X0, Y0, x1 - x0 + 1 + 2 * pad, y1 - y0 + 1 + 2 * pad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plate', type=int, default=8)
    ap.add_argument('--start', type=float, default=58.2083333)
    ap.add_argument('--dur', type=float, default=9.375)
    ap.add_argument('--move', default='in')
    ap.add_argument('--cx', type=float, default=0.5)
    ap.add_argument('--cy', type=float, default=0.5)
    ap.add_argument('--blinks', default='47,168')
    ap.add_argument('--name', default=None)
    ap.add_argument('--no-audio', action='store_true')
    a = ap.parse_args()

    arr = np.asarray(Image.open(os.path.join(L.PL, 'reference', '%02d.webp' % a.plate)).convert('RGB'))
    H, W = arr.shape[:2]
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    pats = [eye_patch(arr, box) for box in EYES]
    nf = int(round(a.dur * FPS))
    starts = [int(v) for v in a.blinks.split(',') if v.strip()]
    print('plate %02d blink: %d frames, blinks at %s, %d frame each'
          % (a.plate, nf, starts, len(BLINK)))

    def squash(i):
        s = 1.0
        for b in starts:
            k = i - b
            if 0 <= k < len(BLINK):
                s = min(s, BLINK[k])
        return s

    def frame(i):
        s = squash(i)
        fr = arr
        if s < 1.0:
            fr = arr.copy()
            for (crop, filled, (px, py, pw, ph)), box in zip(pats, EYES):
                fr[py:py + ph, px:px + pw] = filled
                hh = max(2, int(round(ph * s)))
                im = Image.fromarray(crop).resize((pw, hh), Image.LANCZOS)
                oy = int(round(py + (ph - hh) / 2.0))
                fr[oy:oy + hh, px:px + pw] = np.asarray(im)
        im = Image.fromarray(fr)
        box = L.crop_for(i / max(1, nf - 1), a.move, a.cx, a.cy)
        return im.resize((OW, OH), Image.BICUBIC, box=tuple(int(round(v)) for v in box))

    name = a.name or ('blink_plate%02d' % a.plate)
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
