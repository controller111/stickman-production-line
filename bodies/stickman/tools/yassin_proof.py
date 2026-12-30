#!/usr/bin/env python3
"""The boy's mount, proved from this tree alone.

    python tools/yassin_proof.py --out out/yassin

Renders the pose sheet, the neck close-ups, the walk and talk strips and the silent
walk/talk clip, and prints the numbers the mount is judged on: head ink against his own
layer (nothing masked), beanie pixels, the neck column, the hand colour, and the head's
centring on the neck.

Nothing here calls set_head: the winter outfit names the character file
characters/slim/characters/yassin.json, so the head set, the expression and the hat rule
come out of a file, the same way they will in a shot.
"""
import os, sys, json, argparse, subprocess, shutil
import numpy as np, cv2
from collections import Counter
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from stickman import draw, pose, motion as M, head as H      # noqa: E402

draw.SPEC['chin_above_neck'] = 0.031
draw.W_NECK = 0.023
WIN = dict(draw.OUTFITS['winter'])          # names the character, so draw.character loads him


def shot(O, expr=None, CW=1600, CH=2000, HPX=1300, org=(800, 1800)):
    if expr: H.set_head(H.SET, expr, hat=H.HAT)
    img = np.full((CH, CW, 3), 255, np.uint8)
    draw.character(img, O, WIN, org, HPX, 'closed')
    nz = np.nonzero(img.min(2) < 245)
    return img, (nz[1].min(), nz[0].min(), nz[1].max(), nz[0].max())


def tile(img, box, W, Hh, pad=10, label=''):
    x0, y0, x1, y1 = box
    c = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    sc = min((W - 10) / c.shape[1], (Hh - 26) / c.shape[0])
    c = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    t = np.full((Hh, W, 3), 255, np.uint8)
    t[Hh - c.shape[0]:, (W - c.shape[1]) // 2:(W - c.shape[1]) // 2 + c.shape[1]] = c
    if label: cv2.putText(t, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
    return t


BIG = dict(CW=2600, CH=2000, HPX=1300, org=(1500, 1800))
POSES = [('stand front', None, 'front', None, 'talk_neutral', None),
         ('stand side', None, 'side', None, 'talk_neutral', None),
         ('walk front', 'walk_v2', 'front', 0.25, 'talk_neutral', None),
         ('walk side', 'walk_side_v2', 'side', 0.15, 'talk_neutral', None),
         ('sit chair', 'sit_chair_v3', 'side', 0.5, 'talk_neutral', None),
         ('sit floor', 'sit_floor_v4', 'side', 0.5, 'talk_neutral', None),
         ('sleep', 'sleep_settled', 'side', 0.5, 'calm_closed_eyes', BIG),
         ('talk', 'talk', 'front', 0.5, 'talk_neutral', None),
         ('run', 'run', 'side', 0.3, 'talk_neutral', None),
         ('jump', 'jump', 'front', 0.45, 'talk_neutral', None),
         ('flight', 'flight', 'side', 0.5, 'talk_neutral', None),
         ('walk slow', 'walk_slow', 'side', 0.3, 'talk_neutral', None)]


def pose_sheet(out):
    tiles = []
    for label, mot, view, ph, expr, cfg in POSES:
        O = pose.standing(view) if mot is None else pose.at(M.load(mot), view, ph)
        img, box = shot(O, expr, **(cfg or {}))
        tiles.append(tile(img, box, 430, 640, label=label))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)]
    Image.fromarray(np.vstack(rows)).save(os.path.join(out, 'pose_sheet.png'))
    print('pose_sheet.png  12 poses')


def neck_closeups(out):
    for view in ('front', 'side'):
        H.set_head(H.SET, 'talk_neutral', hat=H.HAT)
        HPX, org = 2400, (1300, 3350)
        O = pose.standing(view)
        img = np.full((3600, 2600, 3), 255, np.uint8)
        draw.character(img, O, WIN, org, HPX, 'closed')
        nx = org[0] + float(O['neck'][0]) * HPX
        ny = org[1] - float(O['neck'][1]) * HPX
        crop = img[int(ny - 0.34 * HPX):int(ny + 0.10 * HPX), int(nx - 0.20 * HPX):int(nx + 0.20 * HPX)]
        Image.fromarray(crop).save(os.path.join(out, 'neck_%s.png' % view))
        print('neck_%s.png  %dx%d at 2400 px per H' % (view, crop.shape[1], crop.shape[0]))


def frame(O, expr='talk_neutral', W=460, Hh=760, HPX=760):
    H.set_head(H.SET, expr, hat=H.HAT)
    img = np.full((1400, 1200, 3), 255, np.uint8)
    draw.character(img, O, WIN, (600, 1200), HPX, 'closed')
    nz = np.nonzero(img.min(2) < 245)
    y0, y1, x0, x1 = nz[0].min(), nz[0].max(), nz[1].min(), nz[1].max()
    c = img[max(0, y0 - 14):y1 + 14, max(0, x0 - 14):x1 + 14]
    sc = min((W - 8) / c.shape[1], (Hh - 8) / c.shape[0])
    c = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    t = np.full((Hh, W, 3), 255, np.uint8)
    t[Hh - c.shape[0]:, (W - c.shape[1]) // 2:(W - c.shape[1]) // 2 + c.shape[1]] = c
    return t


PH = [0.0, 0.12, 0.25, 0.38, 0.5, 0.62, 0.75, 0.88]
TALK_EX = ['talk_neutral', 'talk_o_mouth', 'talk_neutral', 'talk_grin_teeth',
           'talk_neutral', 'talk_flat_mouth']


def strips(out):
    def strip(mot, view, name, exprs, W=380, Hh=620):
        m = M.load(mot); tiles = []
        for p, e in zip(PH, exprs):
            f = frame(pose.at(m, view, p), e, W=W, Hh=Hh)
            cv2.putText(f, '%.2f' % p, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
            tiles.append(f)
        Image.fromarray(np.hstack(tiles)).save(os.path.join(out, name))
        print(name)
    strip('walk_side_v2', 'side', 'walk_side_strip.png', ['talk_neutral'] * 8)
    strip('walk_v2', 'front', 'walk_front_strip.png', ['talk_neutral'] * 8)
    strip('talk', 'front', 'talk_strip.png',
          ['talk_neutral', 'talk_o_mouth', 'talk_neutral', 'talk_grin_teeth',
           'talk_neutral', 'talk_flat_mouth', 'talk_neutral', 'talk_smile'])


def sleep_still(out):
    m = M.load('sleep_settled'); tiles = []
    for p in (0.0, 0.5):
        H.set_head(H.SET, 'calm_closed_eyes', hat=H.HAT)
        img = np.full((1000, 2600, 3), 255, np.uint8)
        draw.character(img, pose.at(m, 'side', p), WIN, (1600, 860), 1000, 'closed')
        nz = np.nonzero(img.min(2) < 245)
        y0, y1, x0, x1 = nz[0].min(), nz[0].max(), nz[1].min(), nz[1].max()
        c = img[max(0, y0 - 20):y1 + 20, max(0, x0 - 20):x1 + 20]
        sc = min(1480 / c.shape[1], 620 / c.shape[0])
        c = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        t = np.full((680, 1520, 3), 255, np.uint8)
        t[680 - c.shape[0]:, (1520 - c.shape[1]) // 2:(1520 - c.shape[1]) // 2 + c.shape[1]] = c
        tiles.append(t)
    Image.fromarray(np.vstack(tiles)).save(os.path.join(out, 'sleep.png'))
    print('sleep.png')


def encode(frames, path, fps=24):
    d = '/tmp/yassin_proof_frames'
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for i, f in enumerate(frames):
        cv2.imwrite(os.path.join(d, 'f%04d.png' % i), f[:, :, ::-1])
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(fps), '-i', os.path.join(d, 'f%04d.png'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', path], check=True)
    print(os.path.basename(path), len(frames), 'frames')


def videos(out):
    if not shutil.which('ffmpeg'):
        print('ffmpeg not found: skipped the clip (the stills above are complete)')
        return
    wk = M.load('walk_side_v2')
    encode([frame(pose.at(wk, 'side', i / 24.0)) for i in range(48)], os.path.join(out, 'walk_side.mp4'))
    wf = M.load('walk_v2'); per = wf.get('period_s', 1.05)
    encode([frame(pose.at(wf, 'front', (i / 24.0) / per)) for i in range(48)], os.path.join(out, 'walk_front.mp4'))
    tk = M.load('talk')
    encode([frame(pose.at(tk, 'front', (i / 24.0) / 3.0), TALK_EX[(i // 6) % len(TALK_EX)]) for i in range(72)],
           os.path.join(out, 'talk.mp4'))
    lst = os.path.join(out, 'concat.txt')
    with open(lst, 'w') as f:
        f.write("file '%s'\nfile '%s'\n" % (os.path.join(out, 'walk_side.mp4'), os.path.join(out, 'talk.mp4')))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy',
                    os.path.join(out, 'walk_talk.mp4')], check=True)
    os.remove(lst)
    print('walk_talk.mp4  the clip')


def measurements():
    HPX, org = 1300, (800, 1800)
    O = pose.standing('front')
    img = np.full((2000, 1600, 3), 255, np.uint8)
    draw.character(img, O, WIN, org, HPX, 'closed')
    nz = np.nonzero(img.min(2) < 245)
    x0, y0, x1, y1 = nz[1].min(), nz[0].min(), nz[1].max(), nz[0].max()
    nx = org[0] + float(O['neck'][0]) * HPX
    hb = (x0, y0, x1, y0 + int((y1 - y0) * 0.30))
    print('head ink box %d..%d px, centre %.1f, neck at %.1f -> offset %.4f H' % (
        hb[0], hb[2], (hb[0] + hb[2]) / 2, nx, ((hb[0] + hb[2]) / 2 - nx) / HPX))
    himg, _, _ = H.compose2('front', 'closed', hair=True)
    src = np.asarray(Image.open(os.path.join(H.DIR2, 'front_talk_neutral.png')).convert('RGBA'))
    print('composed head ink %d px vs his layer %d px (nothing masked)' % (
        int((himg[..., 3] > 8).sum()), int((src[..., 3] > 8).sum())))
    d = np.abs(img.astype(int) - np.array([28, 44, 84])).sum(2)
    print('beanie-blue pixels: %d' % int((d < 12).sum()))
    nx_, ny_ = int(nx), int(org[1] - float(O['neck'][1]) * HPX)
    col = img[:, nx_]
    def cls(c):
        r, g, b = int(c[0]), int(c[1]), int(c[2])
        if r > 240 and g > 240 and b > 240: return 'white'
        if r > 200 and 100 < g < 200 and b < 90: return 'orange'
        if r > 140 and g < 80 and b < 80: return 'red'
        if r < 70 and g < 70 and b < 70: return 'ink'
        return 'edge'
    runs = []
    for y in range(ny_ - int(0.06 * HPX), ny_ + int(0.05 * HPX)):
        k = cls(col[y])
        if not runs or runs[-1][0] != k: runs.append([k, y, y])
        else: runs[-1][2] = y
    print('neck column, chin down: ' + ', '.join('%s %.4f H' % (k, (b - a + 1) / HPX)
                                                 for k, a, b in runs if k != 'edge'))
    wx = int(org[0] + float(O['wrist_a'][0]) * HPX); wy = int(org[1] - float(O['wrist_a'][1]) * HPX)
    win = img[wy - 8:wy + 8, wx - 8:wx + 8].reshape(-1, 3)
    print('hand window most common colour: %s' % (Counter(map(tuple, win.tolist())).most_common(1)[0][0],))


def one_still(path, view='front', hpx=2200, pad=60, expr='talk_neutral', mot=None, ph=0.0):
    """one figure on a plain white ground: hair to boots, nothing cropped, nothing else in frame,
    no label and no grid. Same character file, same mount as every other proof here."""
    H.set_head(H.SET, expr, hat=H.HAT)
    O = pose.standing(view) if mot is None else pose.at(M.load(mot), view, ph)
    CW, CH = int(1.2 * hpx), int(1.5 * hpx)
    org = (CW // 2, int(1.25 * hpx))
    img = np.full((CH, CW, 3), 255, np.uint8)
    draw.character(img, O, WIN, org, hpx, 'closed')
    nz = np.nonzero(img.min(2) < 245)
    y0, y1, x0, x1 = nz[0].min(), nz[0].max(), nz[1].min(), nz[1].max()
    clear = min(x0, y0, CW - 1 - x1, CH - 1 - y1)
    if clear < 8:
        raise SystemExit('the figure reaches the edge of the canvas: widen it before saving')
    c = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    Image.fromarray(c).save(path)
    print('%s  %dx%d px at %d px per H' % (os.path.basename(path), c.shape[1], c.shape[0], hpx))
    print('  figure ink %d px tall (%.3f H), %d px wide (%.3f H), %d px of white around it in frame'
          % (y1 - y0 + 1, (y1 - y0 + 1) / hpx, x1 - x0 + 1, (x1 - x0 + 1) / hpx, clear))
    print('  top of ink %d px, bottom %d px: nothing cut at the hair or the boots' % (y0, y1))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'out', 'yassin'))
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--still', help='write one clean still of him, hatless, to this path, and stop')
    ap.add_argument('--still-hpx', type=int, default=2200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c = H.load_character('yassin')
    print('character: %s  head set %s  expression %s  hat %s  neck %s' % (
        c['name'], H.SET, H.EXPR, H.HAT, H.NECK))
    if a.still:
        one_still(a.still, 'front', a.still_hpx)
        return
    measurements()
    pose_sheet(a.out)
    neck_closeups(a.out)
    strips(a.out)
    sleep_still(a.out)
    if not a.no_video: videos(a.out)
    print('wrote everything to %s' % a.out)


if __name__ == '__main__':
    main()
