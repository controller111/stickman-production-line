"""Build the girl's head layers for the stickman body.

Head = the channel's square head, no hair (heads/square/head_3views sheet), cut to the
three views at the layer canvas and pivot head.py expects. Hair = her long brown hair,
drawn in two parts: the cap and fringe in the layer (this file), the mass that hangs
past the chin in draw.long_hair (it has to be drawn behind the body, not in the layer).
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHEET = os.path.join(ROOT, 'heads', 'square', 'head_3views-8f8a55d6.png')
OUT = os.path.join(ROOT, 'bodies', 'stickman', 'characters', 'slim', 'head')
CANVAS = {'front': (365, 368, 181), 'side': (352, 368, 171), 'back': (365, 368, 183)}
CHIN_Y = 363
BOX_H = {'front': 207, 'side': 204, 'back': 207}
HAIR = (58, 40, 28)
HAIR_HI = (74, 52, 36)
INK = (24, 18, 14)


def boxes():
    a = np.asarray(Image.open(SHEET).convert('RGB'))
    o = (a[..., 0] > 170) & (a[..., 1] > 110) & (a[..., 1] < 190) & (a[..., 2] < 110)
    cols = o.any(0)
    groups, cur = [], None
    for x, v in enumerate(cols):
        if v and cur is None:
            cur = [x, x]
        elif v:
            cur[1] = x
        elif cur is not None:
            if cur[1] - cur[0] > 40:
                groups.append(tuple(cur))
            cur = None
    if cur is not None:
        groups.append(tuple(cur))
    out = []
    for x0, x1 in groups[:3]:
        sub = o[:, x0:x1 + 1]
        yy = np.nonzero(sub.any(1))[0]
        out.append((x0, int(yy.min()), x1 + 1, int(yy.max()) + 1))
    return a, out


def head_layers():
    a, bx = boxes()
    assert len(bx) == 3, bx
    os.makedirs(OUT, exist_ok=True)
    for (x0, y0, x1, y1), view in zip(bx, ('front', 'side', 'back')):
        w, h = x1 - x0, y1 - y0
        crop = Image.open(SHEET).convert('RGB').crop((x0, y0, x1, y1))
        k = BOX_H[view] / h
        crop = crop.resize((int(round(w * k)), BOX_H[view]), Image.LANCZOS)
        cw, ch, cx = CANVAS[view]
        layer = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
        px = int(round(cx - crop.width / 2))
        layer.paste(crop.convert('RGBA'), (px, CHIN_Y - BOX_H[view]))
        layer.save(os.path.join(OUT, '%s_head.png' % view))
        print('head', view, layer.size, 'box at', px, CHIN_Y - BOX_H[view], crop.size)


def hair_layers(scale=3):
    """The mass behind the face (cap + curtains) and the fringe over the brow.

    The face itself stays clear: the hair layer is composited on top of the head, so
    everything inside the face box below the hairline is punched out of the mask.
    """
    for view in ('front', 'side', 'back'):
        cw, ch, cx = CANVAS[view]
        S = scale
        W, H = cw * S, ch * S
        mask = Image.new('L', (W, H), 0)
        d = ImageDraw.Draw(mask)
        top = (CHIN_Y - BOX_H[view]) * S
        half = (109 if view != 'side' else 122) * S
        cxs = cx * S
        out = 12 * S

        # the mass: a dome above the box plus a curtain on each side of it
        d.polygon([(cxs - half - out, top + 46 * S), (cxs - half * .80, top - 16 * S),
                   (cxs - half * .28, top - 34 * S), (cxs, top - 37 * S),
                   (cxs + half * .28, top - 34 * S), (cxs + half * .80, top - 16 * S),
                   (cxs + half + out, top + 46 * S)], fill=255)
        d.polygon([(cxs - half - out, top + 30 * S), (cxs - half + 10 * S, top + 44 * S),
                   (cxs - half + 16 * S, H), (cxs - half - out - 4 * S, H)], fill=255)
        d.polygon([(cxs + half + out, top + 30 * S), (cxs + half - 10 * S, top + 44 * S),
                   (cxs + half - 16 * S, H), (cxs + half + out + 4 * S, H)], fill=255)
        # the fringe across the brow
        if view != 'back':
            xs = (-1.0, -.82, -.64, -.46, -.28, -.10, .08, .26, .44, .62, .80, 1.0)
            dips = (86, 58, 78, 50, 74, 44, 70, 46, 80, 52, 76, 62)
            pts = [(cxs + x * (half + out), top + y * S) for x, y in zip(xs, dips)]
            d.polygon([(cxs - half - out, top - 6 * S), (cxs + half + out, top - 6 * S)] + pts[::-1], fill=255)
        # punch the face out
        if view == 'side':
            d.polygon([(cxs - half * .26, top + 70 * S), (cxs + half + 2 * S, top + 70 * S),
                       (cxs + half + 2 * S, H), (cxs - half * .26, H)], fill=0)
        else:
            d.polygon([(cxs - half + 2 * S, top + 96 * S), (cxs + half - 2 * S, top + 96 * S),
                       (cxs + half - 2 * S, H), (cxs - half + 2 * S, H)], fill=0)
        if view == 'side':
            # the hair keeps the back of the head: put it back on the left third
            d.polygon([(cxs - half - out, top + 20 * S), (cxs - half * .30, top + 20 * S),
                       (cxs - half * .30, H), (cxs - half - out, H)], fill=255)
        img = Image.new('RGBA', (W, H), HAIR + (0,))
        img.putalpha(mask)
        dr = ImageDraw.Draw(img)
        for x, x2 in ((-.86, -.76), (-.50, -.44), (-.10, -.06), (.36, .42), (.78, .72)):
            dr.line([(cxs + x * half, top - 4 * S), (cxs + x2 * half, top + 34 * S)], fill=HAIR_HI + (255,), width=2 * S)
        img = img.resize((cw, ch), Image.LANCZOS)
        img.save(os.path.join(OUT, '%s_hair.png' % view))
        # the engine composites head + mouth only, so the hair is baked into the head layer
        head = Image.open(os.path.join(OUT, '%s_head.png' % view)).convert('RGBA')
        baked = head.copy(); baked.alpha_composite(img)
        baked.save(os.path.join(OUT, '%s_head.png' % view))
        print('hair', view, img.size, '-> baked into head')


HEAD_SCALE = 1.22          # her head reads bigger on the body than the square head does


def enlarge():
    """scale each layer about the chin centre so the head sits bigger on the body"""
    for view in ('front', 'side', 'back'):
        cw, ch, cx = CANVAS[view]
        for kind in ('head', 'hair'):
            p = os.path.join(OUT, '%s_%s.png' % (view, kind))
            if not os.path.exists(p): continue
            im = Image.open(p).convert('RGBA')
            im = im.resize((int(round(cw*HEAD_SCALE)), int(round(ch*HEAD_SCALE))), Image.LANCZOS)
            canvas = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
            canvas.alpha_composite(im, (int(round(cx - cx*HEAD_SCALE)), int(round(CHIN_Y - CHIN_Y*HEAD_SCALE))))
            canvas.save(p)


if __name__ == '__main__':
    head_layers()
    hair_layers()
    enlarge()
