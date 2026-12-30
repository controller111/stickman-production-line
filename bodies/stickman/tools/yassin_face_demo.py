#!/usr/bin/env python3
"""Three short clips that show the performance rig working: a blink, speech, and a gaze.

    python tools/yassin_face_demo.py --out out/face

Each clip is the character head and shoulders on plain white, drawn from the same tree as
everything else: the mouth shapes and the eyelids come from characters/slim/head/yassin2/rig,
cut out of the layers he sent by tools/yassin_face_rig.py.
"""
import os, sys, argparse, subprocess, shutil
import numpy as np, cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from stickman import draw, pose, face as F, head as H      # noqa: E402

draw.SPEC['chin_above_neck'] = 0.031
draw.W_NECK = 0.023
WIN = dict(draw.OUTFITS['winter'])
FPS = 24
HPX = 1500
CW, CH = 1400, 1800
ORG = (CW // 2, 1560)


def render(t, shape=None, eyes='open', gaze=(0.0, 0.0), head_deg=0.0, view='front'):
    O = pose.standing(view)
    O['head'] = head_deg
    img = np.full((CH, CW, 3), 255, np.uint8)
    draw.character(img, O, WIN, ORG, HPX, 'closed',
                   face=dict(shape=shape, eyes=eyes, gaze=gaze))
    nz = np.nonzero(img.min(2) < 245)
    y0 = nz[0].min()                                   # head and shoulders, not the whole figure
    nx = ORG[0] + float(O['neck'][0]) * HPX
    x0 = max(0, int(nx - 0.30 * HPX)); x1 = min(CW, int(nx + 0.30 * HPX))
    y1 = min(CH, int(y0 + 0.60 * HPX))
    return img[max(0, y0 - 24):y1, x0:x1]


def encode(frames, path, box=None):
    d = '/tmp/yassin_face_frames'
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    if box is None:
        h = max(f.shape[0] for f in frames); w = max(f.shape[1] for f in frames)
        box = (w, h)
    w, h = box
    if w % 2: w += 1
    if h % 2: h += 1
    for i, f in enumerate(frames):
        t = np.full((h, w, 3), 255, np.uint8)
        y = (h - f.shape[0]) // 2; x = (w - f.shape[1]) // 2
        t[y:y + f.shape[0], x:x + f.shape[1]] = f
        cv2.imwrite(os.path.join(d, 'f%04d.png' % i), t[:, :, ::-1])
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS), '-i',
                    os.path.join(d, 'f%04d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-crf', '17', path], check=True)
    print(os.path.basename(path), len(frames), 'frames', '%dx%d' % (w, h))


def blink_clip(path, seconds=6.0):
    blinks = F.blink_schedule(seconds, seed=7)
    frames = [render(i / FPS, shape='closed', eyes=F.eyelid(i / FPS, blinks))
              for i in range(int(seconds * FPS))]
    print('blinks at', ['%.2f' % b for b in blinks])
    encode(frames, path)


def talk_clip(path):
    # a sample line, split into the syllables a mouth would hit. Any real track replaces this.
    words = ['أ-نا', 'قا-عد', 'في', 'الشق-ة', 'لوح-دي', 'و-م-فيش', 'حد', 'بيرد']
    cues = F.syllables(words, t0=0.3, rate=0.26, gap=0.05)
    track = F.mouth_track(cues)
    end = cues[-1][1] + 0.9
    blinks = F.blink_schedule(end, seed=11, first=1.4)
    frames = []
    for i in range(int(end * FPS)):
        t = i / FPS
        frames.append(render(t, shape=track(t), eyes=F.eyelid(t, blinks)))
    print('talk track', '%.2f s' % end)
    encode(frames, path)


def side_blink_clip(path, seconds=4.5):
    blinks = F.blink_schedule(seconds, seed=5, first=1.1)
    frames = [render(i / FPS, shape=None, eyes=F.eyelid(i / FPS, blinks), view='side')
              for i in range(int(seconds * FPS))]
    print('side blinks at', ['%.2f' % b for b in blinks])
    encode(frames, path)


def gaze_clip(path):
    keys = [(0.0, 0.0, 0.0), (1.0, -0.020, 0.004), (2.2, -0.020, 0.004),
            (2.8, 0.0, 0.0), (3.6, 0.022, 0.002), (4.8, 0.022, 0.002),
            (5.4, 0.0, -0.006), (6.4, 0.0, -0.006)]
    turns = [(0.0, 0.0), (1.0, -3.0), (2.2, -3.0), (2.8, 0.0), (3.6, 3.0),
             (4.8, 3.0), (5.4, 0.0), (6.4, 0.0)]
    blinks = F.blink_schedule(7.0, seed=3, first=2.0)
    frames = []
    for i in range(int(6.6 * FPS)):
        t = i / FPS
        frames.append(render(t, shape='closed', eyes=F.eyelid(t, blinks),
                             gaze=F.gaze(t, keys), head_deg=F.gaze(t, [(a, b, 0.0) for a, b in turns])[0]))
    encode(frames, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'out', 'face'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c = H.load_character('yassin')
    print('character: %s  head set %s  hat %s  rig front %s side %s'
          % (c['name'], H.SET, H.HAT, H.rig_ready('front'), H.rig_ready('side')))
    blink_clip(os.path.join(a.out, 'blink.mp4'))
    talk_clip(os.path.join(a.out, 'talk.mp4'))
    gaze_clip(os.path.join(a.out, 'gaze.mp4'))
    side_blink_clip(os.path.join(a.out, 'side_blink.mp4'))


if __name__ == '__main__':
    main()
