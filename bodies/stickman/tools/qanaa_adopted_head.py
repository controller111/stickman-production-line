#!/usr/bin/env python3
"""His adopted head with his face layers on it, driven by a slots file instead of constants.

Every position, size and pivot lives in characters/slim/head/face_slots.json, next to the head
layers. This tool reads that file, so new art at any size drops in by editing numbers: nothing
here has to change. A layer whose "file" is null is simply not mounted, which is how the brow
layer sits until his brow art arrives.

The slot is relative to the head PNG's own alpha box and "width" is the target width in head
pixels, so the art is always scaled to the head, never the other way round.

    python tools/qanaa_adopted_head.py  -> out/qanaa/adopted_head_{front,side,back}.png
                                           out/qanaa/adopted_head_sheet.png
                                           out/qanaa/adopted_head_{front,side}_frames/
    writes the layer PNGs the engine reads into characters/slim/head/
"""
import os, json, shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'adopted_head')
OUT = os.path.join(ROOT, 'out', 'qanaa')
INSTALL = os.path.join(ROOT, 'characters', 'slim', 'head')
SLOTS_PATH = os.path.join(INSTALL, 'face_slots.json')
BG = (245, 245, 245)
STATES = ('open', 'half', 'closed')


def slots():
    return json.load(open(SLOTS_PATH))


def ink(img, drop_skin=False):
    """crop to the drawn ink; drop_skin removes the skin-coloured background box some of his
    layers carry, which would otherwise show as a lighter rectangle over his head's orange"""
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


def piece(view, entry, state=None):
    name = entry.get('file')
    if not name:
        return None
    if state is not None:
        name = name.format(state=state)
    p = os.path.join(A, name)
    if not os.path.exists(p):
        return None
    return ink(Image.open(p), drop_skin=entry.get('drop_skin', False))


def place(canvas, art, slot, width, pivot=(0.5, 0.5), soften=0.0, drop_white=False):
    """scale the art to exactly `width` px, put its pivot on the slot, composite it"""
    k = width / art.width
    w, h = max(1, int(round(art.width * k))), max(1, int(round(art.height * k)))
    p = art.resize((w, h), Image.LANCZOS)
    if soften:
        p = p.filter(ImageFilter.GaussianBlur(soften))
    if drop_white:
        b = np.array(p)
        light = (b[..., 0] > 190) & (b[..., 1] > 190) & (b[..., 2] > 190)
        b[..., 3] = np.where(light, 0, b[..., 3])
        p = Image.fromarray(b)
    x = int(round(slot[0] - pivot[0] * w))
    y = int(round(slot[1] - pivot[1] * h))
    canvas.alpha_composite(p, (x, y))


def draw_layers(cv, view, spec, mouth='open', eyes=True, only=None):
    x0, y0, x1, y1 = head_box(view)
    W, H = x1 - x0, y1 - y0
    box = spec.get('cover_drawn')
    if box:
        rgb = cv.getpixel((int(x0 + 0.30 * W), int(y0 + 0.60 * H)))
        ImageDraw.Draw(cv).rectangle(
            [int(x0 + box[0] * W) - 3, int(y0 + box[1] * H) - 3,
             int(x0 + box[2] * W) + 3, int(y0 + box[3] * H) + 3], fill=rgb[:3] + (255,))
    for entry in spec.get('layers', []):
        name = entry.get('name')
        if only is not None and name not in only:
            continue
        if name == 'eyes' and not eyes:
            continue
        state = mouth if name == 'mouth' else None
        art = piece(view, entry, state)
        if art is None:
            continue
        width = entry.get('width', art.width) * entry.get('scale', 1.0)
        if entry.get('blink') == 'squash' and entry.get('_squash'):
            art = art.resize((art.width, max(1, int(round(art.height * 0.04)))), Image.LANCZOS)
        place(cv, art, (x0 + entry['slot'][0] * W, y0 + entry['slot'][1] * H), width,
              entry.get('pivot', (0.5, 0.5)), entry.get('soften', 0.0), entry.get('drop_white', False))


def mounted(view, mouth='open', eyes=True, blink=False):
    head = Image.open(os.path.join(A, view + '_head.png')).convert('RGBA')
    cv = Image.new('RGBA', head.size, (0, 0, 0, 0))
    cv.alpha_composite(head)
    spec = slots()['views'].get(view, {})
    if blink:
        for entry in spec.get('layers', []):
            if entry.get('blink') == 'squash':
                entry = dict(entry, _squash=True)
        spec = json.loads(json.dumps(spec))
        for entry in spec.get('layers', []):
            if entry.get('name') == 'eyes':
                entry['_squash'] = blink
    draw_layers(cv, view, spec, mouth, eyes)
    return cv


def on_bg(im, bg=BG):
    out = Image.new('RGBA', im.size, bg + (255,))
    out.alpha_composite(im)
    return out.convert('RGB')


def blink_frames(view, n=24):
    """mouth cycle open -> half -> closed, and a blink on frames 6-7"""
    seq = ['open', 'open', 'half', 'half', 'open', 'half', 'closed', 'closed', 'half', 'open', 'half', 'closed']
    return [on_bg(mounted(view, seq[i % len(seq)], blink=(i in (6, 7)))) for i in range(n)]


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
    S = slots()['views']
    for view in ('front', 'side', 'back'):
        im = mounted(view, 'closed', eyes=True) if view != 'back' else mounted(view)
        p = os.path.join(INSTALL, view + '_head.png')
        im.save(p); wrote.append(p)
    for view in ('front', 'side'):
        x0, y0, x1, y1 = head_box(view)
        W, H = x1 - x0, y1 - y0
        for state in STATES:
            cv = Image.new('RGBA', Image.open(os.path.join(A, view + '_head.png')).size, (0, 0, 0, 0))
            for entry in S.get(view, {}).get('layers', []):
                if entry.get('name') != 'mouth':
                    continue
                art = piece(view, entry, state)
                if art is None:
                    continue
                width = entry.get('width', art.width) * entry.get('scale', 1.0)
                place(cv, art, (x0 + entry['slot'][0] * W, y0 + entry['slot'][1] * H), width,
                      entry.get('pivot', (0.5, 0.5)), entry.get('soften', 0.0), entry.get('drop_white', False))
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
