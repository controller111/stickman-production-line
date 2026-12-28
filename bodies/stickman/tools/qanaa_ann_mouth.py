#!/usr/bin/env python3
"""Animate the announcer's mouth inside his own plate.

The announcer is a flat plate, so the mouth is a patch: his drawn wedge is cleared
back to skin inside a small polygon, and a mouth is drawn there in his ink and his
browns, opened by the narration's own envelope for the shot's window. Nothing else
on the plate is touched, and the shot's camera move is applied exactly as the cut
builder does it.
"""
import os, sys, json, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
PL = os.path.join(REPO, 'films', 'qanaa', 'plates', 'reference')
FPS, OW, OH = 24, 1280, 720
PW, PH = 2048, 1152
AMP, DRIFT = 0.07, 0.05
INK = (26, 20, 16)
MOUTH_DARK = (92, 44, 37)
MOUTH_MID = (128, 62, 52)

# per-plate mouth patch: polygon to clear, centre, width, max height
PATCH = {
    15: dict(clear=[(893, 536), (990, 552), (974, 596), (895, 600)], c=(934, 566), w=50, h=26),
    3:  dict(clear=[(896, 540), (948, 548), (944, 596), (906, 594)], c=(925, 566), w=42, h=24),
}


def ease(t):
    return t * t * (3 - 2 * t)


def crop_for(t, move, cx=0.5, cy=0.5):
    u = ease(min(1.0, max(0.0, t)))
    if move == 'detail':
        s = 1.45 + 0.04 * u
    elif move == 'in':
        s = 1.0 + AMP * u
    elif move == 'settle':
        s = 1.0 + AMP * (1.0 - u)
    else:
        s = 1.0 + AMP * 0.6
    w, h = PW / s, PH / s
    cx, cy = cx * PW, cy * PH
    if move == 'left':
        cx = cx + (0.5 - u) * DRIFT * PW
    elif move == 'right':
        cx = cx - (0.5 - u) * DRIFT * PW
    x0 = min(max(0.0, cx - w / 2.0), PW - w)
    y0 = min(max(0.0, cy - h / 2.0), PH - h)
    return x0, y0, x0 + w, y0 + h


def envelope(wav, t0, t1, sr):
    """openness 0..1 per frame from the narration, fast attack, slower release"""
    a, b = int(t0 * sr), int(t1 * sr)
    seg = wav[a:b]
    hop = int(sr / FPS)
    n = max(1, (t1 - t0) * FPS)
    rms = np.array([np.sqrt(np.mean(seg[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(int(n))])
    db = 20 * np.log10(rms + 1e-9)
    floor, top = np.percentile(db, 15), np.percentile(db, 92)
    v = np.clip((db - floor - 2.0) / max(1.0, top - floor - 2.0), 0.0, 1.0)
    v = v ** 0.8
    out = np.zeros_like(v)
    prev = 0.0
    for i, x in enumerate(v):
        k = 0.55 if x > prev else 0.22       # fast open, slower close
        prev = prev + (x - prev) * k
        out[i] = prev
    return out


def mouth_layer(w, h, open_amt):
    """his kind of mouth: a dark rounded opening, a thin line when closed"""
    S = 4
    im = Image.new('RGBA', (int(w * 2 * S), int(h * 3 * S)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx, cy = im.size[0] / 2.0, im.size[1] / 2.0
    lw = max(2, int(round(3.4 * S)))
    if open_amt < 0.06:
        d.line([(cx - w * 0.42 * S, cy), (cx + w * 0.42 * S, cy - 0.06 * h * S)], fill=INK + (255,), width=lw)
    else:
        top = cy - h * (0.10 + 0.22 * open_amt) * S
        bot = cy + h * (0.18 + 0.52 * open_amt) * S
        half = w * (0.34 + 0.12 * open_amt) * S
        d.chord([cx - half, top, cx + half, bot], 0, 180, fill=MOUTH_DARK + (255,), outline=INK + (255,), width=lw)
        d.chord([cx - half * 0.72, bot - (bot - top) * 0.45, cx + half * 0.72, bot - (bot - top) * 0.06],
                0, 180, fill=MOUTH_MID + (255,))
    return im.resize((int(w * 2), int(h * 3)), Image.LANCZOS)


def main():
    plate = int(sys.argv[1]); t0 = float(sys.argv[2]); t1 = float(sys.argv[3])
    move = sys.argv[4] if len(sys.argv) > 4 else 'in'
    wav_path = sys.argv[5] if len(sys.argv) > 5 else '/tmp/voice_v6.wav'
    out = sys.argv[6] if len(sys.argv) > 6 else '/tmp/ann_sample.mp4'
    import wave
    w = wave.open(wav_path); sr = w.getframerate()
    wav = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    env = envelope(wav, t0, t1, sr)

    p = PATCH[plate]
    base = Image.open(os.path.join(PL, '%02d.webp' % plate)).convert('RGB')
    skin = np.asarray(base)[int(p['c'][1]) - 40, int(p['c'][0]) + 90]
    skin = tuple(int(x) for x in skin)
    cleared = base.copy()
    ImageDraw.Draw(cleared).polygon(p['clear'], fill=skin)

    ff = '/opt/instinct/media/bin/ffmpeg'
    proc = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', '%dx%d' % (OW, OH), '-r', str(FPS), '-i', '-',
                             '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                             '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    n = len(env)
    for i in range(n):
        fr = cleared.copy()
        a = float(env[i])
        ml = mouth_layer(p['w'], p['h'], a)
        px = int(p['c'][0] - ml.size[0] / 2.0); py = int(p['c'][1] - ml.size[1] / 2.0)
        fr.paste(ml, (px, py), ml)
        box = crop_for(i / max(1, n - 1), move)
        fr = fr.resize((OW, OH), Image.BICUBIC, box=tuple(int(round(v)) for v in box))
        proc.stdin.write(np.asarray(fr, np.uint8).tobytes())
    proc.stdin.close(); proc.wait()
    print('wrote', out, n, 'frames', '%.2fs' % (n / FPS), 'openness max %.2f mean %.2f' % (env.max(), env.mean()))


if __name__ == '__main__':
    main()
