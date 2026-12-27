#!/usr/bin/env python3
"""First minute of «قناة مش موجودة», cut from the repo's stickman body.

python tools/qanaa_first_minute.py            -> out/qanaa/first_minute_720p.mp4
The body, poses and the girl's head/outfit are used exactly as they are in the repo;
the plates come from the user's package (background_no_girl/), the voice is s1c.
"""
import os, sys, json, shutil, subprocess, numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from stickman import pose, draw, motion

W, H, SS = 1920, 1080, 2
OW, OH = 1280, 720
FPS = 24
BG_DIR = '/downloads/pkg/background_no_girl'
OUT = os.path.join(ROOT, 'out', 'qanaa')
CAPS = os.path.join(ROOT, 'films', 'qanaa', 'captions.ass')
VOICE = os.path.join(ROOT, 'motions', 'audio', 'voice_first_minute.wav')
OUTFIT = 'pyjama'

# (start, end, plate, [actors])  actor: pose, x, y, h, [x1 over the shot]
SHOTS = [
    dict(t=(0.00, 3.60), plate='01', actors=[]),
    dict(t=(3.60, 11.70), plate='02', actors=[]),
    dict(t=(11.70, 18.50), plate='04', actors=[]),
    dict(t=(18.50, 25.20), plate='22', actors=[]),
    dict(t=(25.20, 31.65), plate='03', actors=[]),
    dict(t=(31.65, 36.45), plate='15', actors=[]),
    dict(t=(36.45, 43.15), plate='16', actors=[]),
    dict(t=(43.15, 46.45), plate='05',
         actors=[dict(pose='walk', x=300, x1=640, y=930, h=520)]),
    dict(t=(46.45, 53.55), plate='06',
         actors=[dict(pose='walk', x=560, x1=250, y=930, h=520)]),
    dict(t=(53.55, 60.00), plate='04', actors=[dict(pose='stand', x=250, y=930, h=520)]),
]


def cover(path, w=W, h=H):
    im = cv2.imread(path)
    if im is not None:
        im = im[:, :, ::-1]
    if im is None:
        from PIL import Image
        im = np.array(Image.open(path).convert('RGB'))[:, :, ::-1]
    k = max(w / im.shape[1], h / im.shape[0])
    im = cv2.resize(im, (int(round(im.shape[1] * k)), int(round(im.shape[0] * k))), interpolation=cv2.INTER_LANCZOS4)
    x0, y0 = (im.shape[1] - w) // 2, im.shape[0] - h
    return cv2.resize(im[y0:y0 + h, x0:x0 + w], (w * SS, h * SS), interpolation=cv2.INTER_LANCZOS4)


def actor_pose(a, u):
    if a['pose'] == 'walk':
        mot = motion.load('walk_slow')
        p = (u * (a.get('cycles', 2.0))) % 1.0
        return pose.at(mot, 'side', p), a['x'] + (a['x1'] - a['x']) * u
    if a['pose'] == 'sit':
        mot = motion.load('sit')
        return pose.at(mot, 'side', a.get('phase', 0.45)), a['x']
    return pose.standing('side'), a['x']


def main():
    os.makedirs(OUT, exist_ok=True)
    plates = {s['plate']: cover(os.path.join(BG_DIR, s['plate'] + '.webp')) for s in SHOTS}
    n = int(round(SHOTS[-1]['t'][1] * FPS))
    tmp = os.path.join(OUT, '_fm.mp4')
    ff = shutil.which('ffmpeg')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                          '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        s = next(s for s in SHOTS if s['t'][0] <= t < s['t'][1])
        t0, t1 = s['t']
        u = (t - t0) / (t1 - t0)
        img = plates[s['plate']].copy()
        for a in s['actors']:
            O, x = actor_pose(a, u)
            draw.character(img, O, OUTFIT, (x * SS, a['y'] * SS), a['h'] * SS, 'closed')
        f = cv2.resize(img, (OW, OH), interpolation=cv2.INTER_AREA)
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
    out = os.path.join(OUT, 'first_minute_720p.mp4')
    subprocess.check_call([ff, '-y', '-loglevel', 'error', '-i', tmp, '-i', VOICE, '-i', CAPS,
                           '-map', '0:v', '-map', '1:a', '-vf', 'ass=%s' % CAPS,
                           '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p',
                           '-c:a', 'aac', '-b:a', '160k', '-shortest', out])
    os.remove(tmp)
    print('wrote', out)


if __name__ == '__main__':
    main()
