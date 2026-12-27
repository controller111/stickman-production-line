#!/usr/bin/env python3
"""First minute of «قناة مش موجودة» on one compositor: every shot goes through the same
path as the 20s proof clip (soft key, contact shadow, night tint + TV rim).

python tools/qanaa_first_minute.py --part 0 15     -> out/qanaa/_fm_00.mp4
python tools/qanaa_first_minute.py --mux           -> out/qanaa/first_minute_720p.mp4
"""
import os, sys, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qanaa_20s as Q
from stickman import pose, motion

FPS = 24
PLATES = '/downloads/pkg/background_no_girl'
OUT = os.path.join(Q.ROOT, 'out', 'qanaa')
CAPS = os.path.join(Q.ROOT, 'films', 'qanaa', 'captions.ass')
VOICE = os.path.join(Q.ROOT, 'motions', 'audio', 'voice_first_minute.wav')

# (start, end, plate, actor)  actor: kind, x, [x1 for a walk], h
SHOTS = [
    dict(t=(0.00, 6.00), plate='04', kind='seated', x=760),
    dict(t=(6.00, 11.70), plate='02', kind='seated', x=700),
    dict(t=(11.70, 17.40), plate='04', kind='seated', x=800),
    dict(t=(17.40, 23.00), plate='22', kind='seated', x=740),
    dict(t=(23.00, 28.60), plate='03', kind='seated', x=720),
    dict(t=(28.60, 34.10), plate='15', kind='seated', x=780),
    dict(t=(34.10, 39.30), plate='16', kind='seated', x=700),
    dict(t=(39.30, 43.15), plate='04', kind='seated', x=760),
    dict(t=(43.15, 46.45), plate='05', kind='walk', x=300, x1=640),
    dict(t=(46.45, 53.55), plate='06', kind='walk', x=560, x1=250),
    dict(t=(53.55, 60.00), plate='04', kind='stand', x=250),
]

_bg = {}
_sit = None


def plate(name):
    if name not in _bg:
        _bg[name] = Q.cover(os.path.join(PLATES, name + '.webp'))
    return _bg[name]


def shot_at(t):
    for s in SHOTS:
        if s['t'][0] <= t < s['t'][1]:
            return s
    return SHOTS[-1]


def sit_pose(t, u):
    """seated cross-legged, held, with breathing and a slow head/weight drift"""
    global _sit
    if _sit is None:
        _sit = motion.load('sit_floor')
    ph = 0.40 + 0.10 * np.sin(2 * np.pi * t / 7.0)      # stays inside seated_cross_legged
    return pose.at(_sit, 'side', ph), 2.0 * np.sin(2 * np.pi * t / 4.2)


def frame(t):
    s = shot_at(t); u = (t - s['t'][0]) / (s['t'][1] - s['t'][0])
    bg = plate(s['plate']).copy()
    kind = s['kind']
    if kind == 'seated':
        O, bob = sit_pose(t, u)
        x = s['x'] + 10.0 * np.sin(2 * np.pi * t / 11.0)
        y = Q.GROUND + bob
        img, a = Q.render_rgba(O, 'closed')
    elif kind == 'walk':
        mot = motion.load('walk_slow')                 # side view, but at a brisk cadence
        O = pose.at(mot, 'side', ((t - s['t'][0]) / (mot['period_s'] * 0.6)) % 1.0)
        x = s['x'] + (s['x1'] - s['x']) * u
        y = Q.GROUND
        img, a = Q.render_rgba(O, 'closed')
    else:
        O = pose.standing('side')
        x, y = s['x'], Q.GROUND
        img, a = Q.render_rgba(O, 'closed')
    # the TV is on in this room: its light flickers on her face and clothes
    g = 0.93 + 0.09 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 2.7 + 1.3) * np.sin(2 * np.pi * t / 0.83))
    img = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
    Q.stamp(bg, img, a, x, y)
    # slow camera move so no shot sits still
    z = 1.0 + 0.05 * u
    BW, BH = Q.W * Q.SS, Q.H * Q.SS                       # the buffer is supersampled
    cw, ch = int(BW / z), int(BH / z)
    cx = int((BW - cw) / 2 + 40 * Q.SS * (u - 0.5)); cy = int((BH - ch) / 2)
    cx = max(0, min(BW - cw, cx)); cy = max(0, min(BH - ch, cy))
    return cv2.resize(bg[cy:cy + ch, cx:cx + cw], (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)


def render(a, b, path):
    n = int(round((b - a) * FPS))
    p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (Q.OW, Q.OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    for i in range(n):
        fr = frame(a + i / FPS)
        p.stdin.write(fr.tobytes())   # cover()/stamp work in RGB; the pipe takes RGB as-is
    p.stdin.close(); p.wait()
    print('wrote', path)


def mux():
    parts = sorted(f for f in os.listdir(OUT) if f.startswith('_fm_') and f.endswith('.mp4'))
    lst = os.path.join(OUT, '_fm.txt')
    with open(lst, 'w') as fh:
        for f in parts:
            fh.write("file '%s'\n" % os.path.join(OUT, f))
    cat = os.path.join(OUT, '_fm_all.mp4')
    subprocess.check_call(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', cat])
    out = os.path.join(OUT, 'first_minute_720p.mp4')
    subprocess.check_call(['ffmpeg', '-y', '-v', 'error', '-i', cat, '-i', VOICE,
                           '-vf', 'ass=%s' % CAPS, '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p',
                           '-c:a', 'aac', '-shortest', out])
    print('wrote', out)


if __name__ == '__main__':
    if '--mux' in sys.argv:
        mux()
    else:
        a = float(sys.argv[sys.argv.index('--part') + 1]); b = float(sys.argv[sys.argv.index('--part') + 2])
        render(a, b, os.path.join(OUT, '_fm_%02d.mp4' % int(a)))
