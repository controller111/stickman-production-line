#!/usr/bin/env python3
"""python run.py sheets          -> outfit sheet, turnaround, motion sheet
python run.py video walk side [outfit]      python run.py talk front [outfit] [voice.wav]"""
import os, sys, json, math, shutil, subprocess, numpy as np, cv2
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
from stickman import pose, draw, motion, talk
OUT = os.path.join(ROOT, 'out'); W, H, SS = 1920, 1080, 2

def background(shift=0.0, ground=960):
    img = np.zeros((H*SS, W*SS, 3), np.uint8)
    for y in range(H*SS):
        u = y/(H*SS); img[y] = (int(150+80*u), int(196+45*u), int(236+12*u))
    g = ground*SS; img[g-100*SS:g] = (112, 168, 92); img[g:] = (212, 201, 188)
    step = 180*SS
    for x in range(-int(shift*SS) % step - step, W*SS, step): cv2.line(img, (x, g), (x-30*SS, H*SS), (184, 172, 160), 2*SS)
    cv2.line(img, (0, g), (W*SS, g), (150, 138, 130), 3*SS)
    return img

def down(img): return cv2.resize(img, (img.shape[1]//SS, img.shape[0]//SS), interpolation=cv2.INTER_AREA)

def stand_tile(view, outfit, w=420, h=760, hpx=640, mouth='open', bg=(255, 255, 255)):
    img = np.full((h*SS, w*SS, 3), bg, np.uint8)
    draw.character(img, pose.standing(view), outfit, (w*SS/2, (h-30)*SS), hpx*SS, mouth)
    return down(img)

def save(name, img): cv2.imwrite(os.path.join(OUT, name), img[:, :, ::-1])

def grid(t, n=7):
    t = t+[np.full_like(t[0], 255)]*((-len(t)) % n)
    return np.vstack([np.hstack(t[i:i+n]) for i in range(0, len(t), n)])

def sheets():
    names = [n for n in draw.OUTFITS if n != 'base']
    tiles = [stand_tile('front', n) for n in names]
    save('outfits_front.png', grid(tiles))
    for v in ('side', 'back'):
        save('outfits_%s.png' % v, grid([stand_tile(v, n) for n in names]))
    save('turnaround_skin.png', np.hstack([stand_tile(v, 'base', 520) for v in ('front', 'side', 'back')]))
    rows = []
    for name, view, outfit, phases in (('walk', 'front', 'school', (0, .15, .3, .5, .65, .8)), ('walk_slow', 'side', 'football', (0, .15, .3, .5, .65, .8)),
                                       ('run', 'side', 'basketball', (0, .1, .25, .4, .55, .75)), ('sit', 'side', 'thobe', (0, .2, .33, .5, .75, .95))):
        mot = motion.load(name); row = []
        for p in phases:
            img = np.full((600*SS, 420*SS, 3), (226, 236, 246), np.uint8)
            draw.character(img, pose.at(mot, view, p), outfit, (220*SS, 570*SS), 520*SS, 'closed'); row.append(down(img))
        rows.append(np.hstack(row))
    save('motions.png', np.vstack(rows))

def write(path, frames, fps=24):
    ff = shutil.which('ffmpeg')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(fps), '-i', '-',
                          '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'veryfast', path], stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()

def video(name, view, outfit='school', seconds=4.0):
    mot = motion.load(name); fps = 24
    travel = mot.get('speed_H_per_s', 0.0)*pose.K if view == 'side' else 0.0
    if name == 'walk' and view == 'side':
        mot = motion.load('walk_slow'); mot['period_s'] = motion.load('walk')['period_s']; travel = 0.4185*pose.K/mot['period_s']
    if name == 'walk_slow' and view == 'side': travel = 0.4185*pose.K/mot['period_s']
    cache = {}
    def frames():
        for f in range(int(seconds*fps)):
            key = round(travel*f/fps*720) % 180
            img = background(key).copy()
            draw.character(img, pose.at(mot, view, f/fps/mot['period_s']), outfit, (960*SS, 960*SS), 720*SS)
            yield down(img)
    write(os.path.join(OUT, '%s_%s_%s.mp4' % (name, view, outfit)), frames())

def speak(view, outfit='school', wav=None):
    wav = wav or os.path.join(ROOT, 'motions', 'audio', 'speech_ar.wav')
    cfg = motion.load('talk')['lipsync']; a, r = talk.read_wav(wav); mouths = talk.mouth_track(a, r, 24, cfg)
    base = {}
    def frames():
        for m in mouths:
            if m not in base:
                img = background(); draw.character(img, pose.standing(view), outfit, (960*SS, 960*SS), 720*SS, m); base[m] = down(img)
            yield base[m]
    tmp = os.path.join(OUT, '_t.mp4'); out = os.path.join(OUT, 'talk_%s_%s.mp4' % (view, outfit)); write(tmp, frames())
    subprocess.check_call([shutil.which('ffmpeg'), '-y', '-loglevel', 'error', '-i', tmp, '-i', wav, '-c:v', 'copy', '-c:a', 'aac', out]); os.remove(tmp)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'sheets'
    if cmd == 'sheets': sheets()
    elif cmd == 'video': video(*sys.argv[2:])
    elif cmd == 'talk': speak(*sys.argv[2:])
