#!/usr/bin/env python3
"""Ten-second test film: Lara on the catalogue - one scene moving, one scene angry.

Vertical 1080x1920, fixed camera in both scenes, flat background, no captions. The body is the
engine's, the outfit is the one lara.json names, the head is the installed head layer with his wig
cut over it, and the angry face is row 2 column 1 of his expression sheet - his own brows, eyes and
mouth - on the bare head at the front face's eye slot.

Every frame is rendered on its own. Nothing is held: scene 1 walks on a per-frame pose and then
breathes, sways and blinks; scene 2 acts the anger with the brow pressing down, the eyes narrowing,
a breath in the torso and a small head sway, all interpolated per frame.

The head layer the engine reads is the one the line installed - characters/slim/head, written by
tools/qanaa_adopted_head.py from the slots file. This film writes its own per-frame variants of that
layer (blink, the acted anger) into the same installed folder, because that is where head.py looks,
and puts the installed face back when the render ends. The canvas is padded so the wig can hang past
the head, and head.py's crop origin moves by the same padding so the chin pivot stays put. Nothing in
stickman/ is edited.

Every placement number comes from characters/slim/head/face_slots.json: the front and side face
slots, and the film's own section (which cell acts the anger, where its eye line sits, how far the
brow presses). The film holds no placement numbers of its own.

    python tools/qanaa_test_film.py -> out/qanaa/test_film_10s.mp4
"""
import os, sys, json, math, shutil, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qanaa_adopted_head as AH
import qanaa_hair
import qanaa_20s as Q
from stickman import pose, motion, head as headlib

OUT = os.path.join(ROOT, 'out', 'qanaa')
SHEET = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'face_sheet')
W, H = 1080, 1920
FPS = 24
N = 240
CUT = 120                         # frame the second scene starts on
PAD = 320
BG_COL = (246, 246, 248)          # flat, per the background rule: one colour, no baked light
T_WALK0, T_WALK_END = 0.6, 2.05   # she stands, walks, then stays alive to the cut
INSTALL = os.path.join(ROOT, 'characters', 'slim', 'head')
SLOTS = json.load(open(os.path.join(INSTALL, 'face_slots.json')))
FILM = SLOTS['film']
ANGRY_CELL = FILM['angry_cell']
EYES_SLOT = (FILM['angry_eye_x'], FILM['angry_eye_line'])
EYES_W = FILM['eyes_width']
FMAP = SLOTS['face_map']
CROP0 = {v: tuple(headlib.CROP[v]) for v in ('front', 'side', 'back')}


def angry_head(brow_dy=0.0, eye_squash=1.0, eye_dy=0.0):
    """the bare front head with his angry cell's brow, eyes and mouth on it.

    Each layer takes its own position and its own size from its own ink box inside his cell,
    as a fraction of his cell's face box, mapped onto our face box (face_slots.json -> face_map).
    No layer is scaled or placed by another layer's factor. brow_dy presses the brow down,
    eye_squash narrows the eyes, both in head pixels, so the expression can be acted frame by
    frame instead of held as one picture."""
    idx = json.load(open(os.path.join(SHEET, 'index_raw.json')))
    cell = [c for c in idx['cells'] if c['cell'] == ANGRY_CELL][0]
    L = cell['layers']
    head = Image.open(os.path.join(AH.A, 'bare', 'front_head.png')).convert('RGBA')
    fx0, fy0, fw, fh = FMAP['face_box']
    cv = head.copy()
    # cover the head art's own drawn mouth, the same way the adopted-head path does, so his
    # mouth slice is the only mouth on the face
    hx0, hy0, hx1, hy1 = AH.head_box('front')
    HW, HH = hx1 - hx0, hy1 - hy0
    box = SLOTS['views']['front'].get('cover_drawn')
    if box:
        rgb = cv.getpixel((int(hx0 + 0.30 * HW), int(hy0 + 0.60 * HH)))
        ImageDraw.Draw(cv).rectangle(
            [int(hx0 + box[0] * HW) - 3, int(hy0 + box[1] * HH) - 3,
             int(hx0 + box[2] * HW) + 3, int(hy0 + box[3] * HH) + 3], fill=rgb[:3] + (255,))
    for band in ('brow', 'eyes', 'mouth'):
        art = Image.open(os.path.join(SHEET, 'slices', L[band]['file'])).convert('RGBA')
        frx, fry, frw = FMAP['layers'][band]
        width = frw * fw
        h_ = max(1, int(round(art.height * width / art.width)))
        art = art.resize((max(1, int(round(width))), h_), Image.LANCZOS)
        dy = brow_dy if band == 'brow' else (eye_dy if band == 'eyes' else 0.0)
        if band == 'eyes' and eye_squash != 1.0:
            art = art.resize((art.width, max(1, int(round(art.height * eye_squash)))), Image.LANCZOS)
        cx = fx0 + frx * fw
        cy = fy0 + fry * fh
        at = (int(round(cx - art.width / 2)), int(round(cy - art.height / 2 + dy)))
        cv.alpha_composite(art, at)
    return cv


def stamp_small_shadow(bg, img, a, x, y):
    """Q.stamp's contact shadow is 0.30 of the character height wide, which runs off a 1080 frame
    at the edges; this draws the same shadow at 0.16 so it stays inside."""
    hpx, ss = Q.HPX, Q.SS
    px = int(round(x * ss - img.shape[1] / 2)); py = int(round(y * ss - img.shape[0] * 0.88))
    cx_, cy_ = int(round(x * ss)), int(round(y * ss + 3 * ss))
    rx_, ry_ = int(0.16 * hpx * ss), int(0.030 * hpx * ss)
    bx0, bx1 = max(0, cx_ - rx_ - 30), min(bg.shape[1], cx_ + rx_ + 30)
    by0, by1 = max(0, cy_ - ry_ - 30), min(bg.shape[0], cy_ + ry_ + 30)
    if bx1 > bx0 and by1 > by0:
        sh = np.zeros((by1 - by0, bx1 - bx0), np.float32)
        cv2.ellipse(sh, (cx_ - bx0, cy_ - by0), (rx_, ry_), 0, 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 7 * ss)
        roi = bg[by0:by1, bx0:bx1].astype(np.float32)
        bg[by0:by1, bx0:bx1] = np.clip(roi * (1 - 0.42 * sh[..., None]), 0, 255).astype(np.uint8)
    H_, W_ = img.shape[:2]
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(bg.shape[1], px + W_), min(bg.shape[0], py + H_)
    if x1 <= x0 or y1 <= y0: return
    sub = img[y0 - py:y1 - py, x0 - px:x1 - px]
    al = (a[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255.0)[..., None]
    bg[y0:y1, x0:x1] = (sub * al + bg[y0:y1, x0:x1] * (1 - al)).astype(np.uint8)


def stamp_centred(bg, img, a, target_cx, y):
    """place the character so the whole drawn figure - ponytail included - is centred on target_cx"""
    ys, xs = np.nonzero(a)
    bx = (xs.min() + xs.max()) / 2.0
    stamp_small_shadow(bg, img, a, target_cx - (bx - img.shape[1] / 2.0), y)


def head_layer(view, base):
    """head plus wig on a padded canvas, and the crop shift that keeps the chin pivot in place"""
    x0, y0, x1, y1 = AH.head_box(view)
    cv = Image.new('RGBA', (base.width + 2 * PAD, base.height + 2 * PAD), (0, 0, 0, 0))
    cv.alpha_composite(base, (PAD, PAD))
    # the fringe trim to his hairline curve is parked, not in use: on our face box his fractions
    # leave a bald forehead. His cut is placed exactly as it was, with the lock behind the head.
    hair, dx, dy, lock, lx, ly, trimmed = qanaa_hair.fit_parts(view, x1 - x0, y1 - y0)
    # his long lock hangs behind the head: drawn first, so its cut top edge is hidden by the head
    # and it reads as one mass with the hair above instead of a brown shape stuck on the cheek
    if lock is not None:
        cv.alpha_composite(lock, (PAD + x0 + int(round(lx)), PAD + y0 + int(round(ly))))
    cv.alpha_composite(base, (PAD, PAD))
    cv.alpha_composite(hair, (PAD + x0 + int(round(dx)), PAD + y0 + int(round(dy))))
    return cv


MOUTHS = {}


def prepare():
    """the installed mouth layers, kept unpadded in memory so every install can pad them"""
    for view in ('front', 'side'):
        p = os.path.join(INSTALL, '%s_mouth_closed.png' % view)
        MOUTHS[view] = Image.open(p).convert('RGBA')


def install(variant):
    """write this variant's head layers where head.py reads them, padded for the wig"""
    for view in ('front', 'side', 'back'):
        if view == 'back':
            base = AH.mounted('back')
        else:
            base = AH.mounted(view, 'closed', blink=(variant == 'blink'))
        if view == 'front' and variant == 'angry':
            base = angry_head()
        head_layer(view, base).save(os.path.join(INSTALL, view + '_head.png'))
        if view in MOUTHS:
            m = Image.new('RGBA', (MOUTHS[view].width + 2 * PAD, MOUTHS[view].height + 2 * PAD), (0, 0, 0, 0))
            m.alpha_composite(MOUTHS[view], (PAD, PAD))
            m.save(os.path.join(INSTALL, '%s_mouth_closed.png' % view))
    headlib._c.clear()
    for view in ('front', 'side', 'back'):
        c = CROP0[view]
        headlib.CROP[view] = (c[0] - PAD, c[1] - PAD, c[2], c[3])


def use(_=None):
    headlib._c.clear()


def restore():
    """put the installed, unpadded face back and hand the engine its own crop back"""
    AH.install()
    for view in ('front', 'side', 'back'):
        headlib.CROP[view] = CROP0[view]
    headlib._c.clear()


def bg_frame():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BG_COL
    return img


def scene1(blink, mot, px_s, sink):
    Q.HPX = 1050
    x0, ground = 500.0, 1700
    out = []
    blink_on = False
    for i in range(CUT):
        u = i / FPS
        walk_t = min(max(0.0, u - T_WALK0), T_WALK_END - T_WALK0)
        x = x0 + px_s * walk_t
        blinking = (3.05 <= u <= 3.25) or (4.45 <= u <= 4.65)
        if blinking != blink_on:
            install('blink' if blinking else 'neutral')
            blink_on = blinking
        if T_WALK0 < u < T_WALK_END:
            O = pose.at(mot, 'side', (walk_t / mot['period_s']) % 1.0)
        else:
            O = dict(pose.standing('side'))
            O['torso'] = O.get('torso', 0.0) + 2.2 * math.sin(2 * math.pi * u / 2.4)
            O["head"] = O.get("head", 0.0) + 1.5 * math.sin(2 * math.pi * u / 3.0 + 0.7)
        img, a = Q.render_rgba(O, tint=False)
        bg = bg_frame()
        stamp_small_shadow(bg, img, a, x, ground)
        sink(bg)
        out.append(bg if i == 80 else None)
    return [f for f in out if f is not None]


def scene2(sink):
    """the anger acted: brow pressing down, eyes narrowing, a breath and a small head sway"""
    Q.HPX = 1500
    out = []
    for i in range(CUT):
        p = i / (CUT - 1)
        brow_dy = FILM['brow_press_px'] * min(1.0, p / 0.30)
        if p > 0.80:
            brow_dy -= FILM['brow_release_px'] * (p - 0.80) / 0.20
        eye_squash = 1.0 - FILM['eye_squash'] * min(1.0, p / 0.35)
        base = angry_head(brow_dy=brow_dy, eye_squash=eye_squash, eye_dy=brow_dy * FILM['eye_follow'])
        head_layer('front', base).save(os.path.join(INSTALL, 'front_head.png'))
        use()
        O = dict(pose.standing('front'))
        O['torso'] = O.get('torso', 0.0) + 1.8 * math.sin(2 * math.pi * p * 2.0)
        O['head'] = O.get('head', 0.0) + 2.5 * math.sin(2 * math.pi * p * 1.5 + 0.5)
        img, a = Q.render_rgba(O, tint=False)
        bg = bg_frame()
        stamp_centred(bg, img, a, W / 2, 1840)
        sink(bg)
        out.append(bg if i == 60 else None)
    return [f for f in out if f is not None]


def main():
    os.makedirs(OUT, exist_ok=True)
    Q.SS = 1
    Q.OW, Q.OH = W, H
    Q.PYJ = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'outfits_pyjama_v2.json')))
    ff = shutil.which('ffmpeg') or '/opt/instinct/media/bin/ffmpeg'

    prepare()
    install('neutral')
    mot = motion.load('walk_slow')
    Q.HPX = 1050
    px_s = Q.fit_speed(mot)
    print('walk %.0f px/s' % px_s)

    tmpv = os.path.join(OUT, '_test10.mp4')
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                          '-pix_fmt', 'yuv420p', tmpv], stdin=subprocess.PIPE)

    def sink(bg):
        p.stdin.write(bg.tobytes())

    s1 = scene1('blink', mot, px_s, sink)
    print('scene 1 done')
    install('angry')
    s2 = scene2(sink)
    print('scene 2 done')
    p.stdin.close(); p.wait()
    out = os.path.join(OUT, 'test_film_10s.mp4')
    os.replace(tmpv, out)
    cv2.imwrite(os.path.join(OUT, 'test_film_scene1.png'), s1[0][:, :, ::-1])
    cv2.imwrite(os.path.join(OUT, 'test_film_scene2_angry.png'), s2[0][:, :, ::-1])
    print('wrote', out, os.path.getsize(out))
    restore()
    print('installed face restored')


if __name__ == '__main__':
    main()
