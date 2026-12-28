#!/usr/bin/env python3
"""His adopted head, mounted on the line as the head layer, with his eyes and mouths.

New files only. Nothing in stickman/ (head.py, draw.py, run.py) and no engine data file is
written or read. This tool builds the mounted head itself, so the engine can be pointed at the
result later by whoever owns spec.json.

Slots, all as fractions of the head PNG's own alpha box, taken from the square head plate the
layers were drawn on (365x368): mouth centre 0.447 across, 0.908 down; the eye pair spans 0.34
of the head width, centred on the same vertical as the mouth; the side eye sits 0.80 across,
the side mouth 0.82 across. Brows: no brow art exists in the line, so the brow layer is empty.

    python tools/qanaa_adopted_head.py  -> out/qanaa/adopted_head_{front,side,back}.png
                                           out/qanaa/adopted_head_sheet.png
                                           out/qanaa/adopted_head_{front,side}.mp4
"""
import os, glob, shutil
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head')
OUT = os.path.join(ROOT, 'out', 'qanaa')
INSTALL = os.path.join(ROOT, 'characters', 'slim', 'head')

# the square plate the mouth layers were drawn on
PLATE_W, PLATE_H = 365.0, 368.0
MOUTH_AT = {'front': (0.517, 0.728), 'side': (0.745, 0.730)}
EYES_AT = {'front': (0.517, 0.600), 'side': (0.720, 0.550)}
EYE_SPAN = 0.30          # eye pair width / head width
MOUTH_SPAN = {'front': 0.200, 'side': 0.095}   # mouth width / head width
BG = (245, 245, 245)


def ink(img, drop_skin=False):
    """crop to the drawn ink; drop_skin removes the skin-coloured box some of his mouth layers
    carry, which would otherwise show as a lighter rectangle over his head's orange"""
    a = np.array(img.convert('RGBA'))
    if drop_skin:
        import cv2
        r, g, b = a[..., 0].astype(int), a[..., 1].astype(int), a[..., 2].astype(int)
        skin = ((r > 165) & (g > 95) & (b < 150)).astype(np.uint8)
        h, w = skin.shape
        m = np.zeros((h + 2, w + 2), np.uint8)
        for x in range(w):
            for y in (0, h - 1):
                if skin[y, x]:
                    cv2.floodFill(skin, m, (x, y), 0)
        for y in range(h):
            for x in (0, w - 1):
                if skin[y, x]:
                    cv2.floodFill(skin, m, (x, y), 0)
        a[..., 3] = np.where(skin > 0, 0, a[..., 3])
        img = Image.fromarray(a)
    ys, xs = np.where(a[..., 3] > 128)
    return img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def head_box(view):
    a = np.array(Image.open(os.path.join(A, view + '_head.png')).convert('RGBA'))[..., 3]
    ys, xs = np.where(a > 128)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def place(canvas, piece, cx, cy, span, soften=0.0, drop_white=False):
    """scale piece to span px wide, centre it on cx,cy, composite it"""
    k = span / piece.width
    w, h = max(1, int(round(piece.width * k))), max(1, int(round(piece.height * k)))
    p = piece.resize((w, h), Image.LANCZOS)
    if soften:
        from PIL import ImageFilter
        p = p.filter(ImageFilter.GaussianBlur(soften))
    if drop_white:
        b = np.array(p)
        light = (b[..., 0] > 190) & (b[..., 1] > 190) & (b[..., 2] > 190)
        b[..., 3] = np.where(light, 0, b[..., 3])
        p = Image.fromarray(b)
    canvas.alpha_composite(p, (int(round(cx - w / 2)), int(round(cy - h / 2))))


# the mouth he drew on the head, as fractions of the head box; the animated mouth covers it
DRAWN_MOUTH = {'front': (0.489, 0.727, 0.544, 0.757), 'side': None}


def patch(canvas, view, x0, y0, W, H):
    box = DRAWN_MOUTH.get(view)
    if not box:
        return
    px0, py0 = int(x0 + box[0] * W) - 3, int(y0 + box[1] * H) - 3
    px1, py1 = int(x0 + box[2] * W) + 3, int(y0 + box[3] * H) + 3
    rgb = canvas.getpixel((int(x0 + 0.30 * W), int(y0 + 0.60 * H)))
    d = ImageDraw.Draw(canvas)
    d.rectangle([px0, py0, px1, py1], fill=rgb[:3] + (255,))


def mounted(view, mouth='open', eyes=True):
    head = Image.open(os.path.join(A, view + '_head.png')).convert('RGBA')
    x0, y0, x1, y1 = head_box(view)
    W, H = x1 - x0, y1 - y0
    cv = Image.new('RGBA', head.size, (0, 0, 0, 0))
    cv.alpha_composite(head)
    patch(cv, view, x0, y0, W, H)
    if eyes and view != 'back':
        ep = ink(Image.open(os.path.join(A, view + ('_eyes.png' if view == 'front' else '_eye.png'))))
        mx, my = EYES_AT[view]
        place(cv, ep, x0 + mx * W, y0 + my * H, EYE_SPAN * W if view == 'front' else ep.width * (W / PLATE_W))
    if view != 'back':
        mp = ink(Image.open(os.path.join(A, '%s_mouth_%s.png' % (view, mouth))), drop_skin=(view == 'side'))
        mx, my = MOUTH_AT[view]
        place(cv, mp, x0 + mx * W, y0 + my * H, MOUTH_SPAN[view] * W, soften=0.6 if view == 'side' else 0.0, drop_white=(view == 'side'))
    return cv


def on_bg(im, bg=BG):
    out = Image.new('RGBA', im.size, bg + (255,))
    out.alpha_composite(im)
    return out.convert('RGB')


def blink_frames(view, n=24, base_mouth='half'):
    """mouth cycle open -> half -> closed -> half, and an eye blink on frames 6-7"""
    seq = ['open', 'open', 'half', 'half', 'open', 'half', 'closed', 'closed', 'half', 'open', 'half', 'closed']
    frames = []
    for i in range(n):
        im = mounted(view, seq[i % len(seq)], eyes=True)
        if i in (6, 7):          # blink: squash the eye layer to a lid line
            im = mounted(view, seq[i % len(seq)], eyes=False)
            head = Image.open(os.path.join(A, view + '_head.png')).convert('RGBA')
            x0, y0, x1, y1 = head_box(view)
            W, H = x1 - x0, y1 - y0
            ep = ink(Image.open(os.path.join(A, view + ('_eyes.png' if view == 'front' else '_eye.png'))))
            lid = ep.resize((max(1, int(ep.width * (EYE_SPAN * W if view == 'front' else ep.width * (W / PLATE_W)) / ep.width)), 3), Image.LANCZOS)
            mx, my = EYES_AT[view]
            cv = Image.new('RGBA', head.size, (0, 0, 0, 0)); cv.alpha_composite(im)
            span = EYE_SPAN * W if view == 'front' else ep.width * (W / PLATE_W)
            place(cv, lid, x0 + mx * W, y0 + my * H, span)
            mp = ink(Image.open(os.path.join(A, '%s_mouth_%s.png' % (view, seq[i % len(seq)]))), drop_skin=(view == 'side'))
            mmx, mmy = MOUTH_AT[view]
            place(cv, mp, x0 + mmx * W, y0 + mmy * H, MOUTH_SPAN[view] * W)
            im = cv
        frames.append(on_bg(im))
    return frames


def sheet(front, side, back):
    tiles = [('FRONT', front), ('SIDE', side), ('BACK', back)]
    h = max(t.height for _, t in tiles)
    w = sum(t.width for _, t in tiles) + 40
    out = Image.new('RGB', (w, h + 30), (255, 255, 255))
    d = ImageDraw.Draw(out); x = 0
    for name, t in tiles:
        d.text((x + 6, 6), name, fill=(0, 0, 0)); out.paste(t, (x, 28)); x += t.width + 20
    return out


def install():
    """the head layer and its mouths where head.py reads them; spec.json is not touched"""
    os.makedirs(INSTALL, exist_ok=True)
    wrote = []
    for view in ('front', 'side', 'back'):
        im = mounted(view, 'closed', eyes=True) if view != 'back' else mounted(view)
        p = os.path.join(INSTALL, view + '_head.png')
        im.save(p); wrote.append(p)
    for view in ('front', 'side'):
        for state in ('open', 'half', 'closed'):
            mp = ink(Image.open(os.path.join(A, '%s_mouth_%s.png' % (view, state))), drop_skin=(view == 'side'))
            x0, y0, x1, y1 = head_box(view); W, H = x1 - x0, y1 - y0
            span = MOUTH_SPAN[view] * W
            k = span / mp.width
            mp = mp.resize((max(1, int(round(mp.width * k))), max(1, int(round(mp.height * k)))), Image.LANCZOS)
            cv = Image.new('RGBA', Image.open(os.path.join(A, view + '_head.png')).size, (0, 0, 0, 0))
            mx, my = MOUTH_AT[view]
            cv.alpha_composite(mp, (int(round(x0 + mx * W - mp.width / 2)), int(round(y0 + my * H - mp.height / 2))))
            p = os.path.join(INSTALL, '%s_mouth_%s.png' % (view, state))
            cv.save(p); wrote.append(p)
    return wrote


def main():
    os.makedirs(OUT, exist_ok=True)
    ims = {}
    for view in ('front', 'side', 'back'):
        im = on_bg(mounted(view, 'open'))
        im.save(os.path.join(OUT, 'adopted_head_%s.png' % view))
        ims[view] = im
        print('%-6s head box %s  -> %s' % (view, head_box(view), im.size))
    sheet(ims['front'], ims['side'], ims['back']).save(os.path.join(OUT, 'adopted_head_sheet.png'))
    print('installed:', len(install()), 'files in', INSTALL)
    for view in ('front', 'side'):
        frames = blink_frames(view)
        d = os.path.join(OUT, 'adopted_head_%s_frames' % view)
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        for i, f in enumerate(frames):
            f.save(os.path.join(d, '%02d.png' % i))
        print(view, 'frames', len(frames), d)


if __name__ == '__main__':
    main()
