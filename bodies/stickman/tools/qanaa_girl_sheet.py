#!/usr/bin/env python3
"""One comparison image: the reference sheet, then the girl's three views, then her ten expressions.

    python3 qanaa_girl_sheet.py   ->  /downloads/girl_head_sheet.png
"""
import os
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
REF = os.path.join(REPO, 'heads', 'square', 'head_3views-8f8a55d6.png')
GIRL = os.path.join(REPO, 'heads', 'square', 'girl')
OUT = '/downloads/girl_head_sheet.png'
EXPR = ['00_neutral', '01_happy', '02_surprised', '03_sad', '04_angry', '05_silly', '06_laughing',
        '07_sleepy', '08_crying', '09_worried']
BG = (250, 250, 250, 255)
INK = (30, 26, 24, 255)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
W = 2200
M = 40
f = ImageFont.truetype(FONT, 30)
fs = ImageFont.truetype(FONT, 22)


def label(d, xy, text, font=f):
    d.text(xy, text, font=font, fill=INK)


# measure the pieces
ref = Image.open(REF).convert('RGB')
ref_w = W - 2 * M
ref_s = ref.resize((ref_w, int(ref.height * ref_w / ref.width)), Image.LANCZOS)
views = [Image.open(os.path.join(GIRL, v + '.png')).convert('RGBA') for v in ('front', 'side', 'back')]
vmax = max(i.height for i in views)
vs = 380.0 / vmax
views = [i.resize((int(i.width * vs), int(i.height * vs)), Image.LANCZOS) for i in views]
ex = [Image.open(os.path.join(GIRL, e + '.png')).convert('RGBA') for e in EXPR]
es = (W - 2 * M) / (len(ex) * (ex[0].width + 16.0))            # fit all ten across the page
ex = [i.resize((int(i.width * es), int(i.height * es)), Image.LANCZOS) for i in ex]
ecell = max(i.width for i in ex) + 16
erow_h = max(i.height for i in ex)

H = M + 44 + ref_s.height + 40 + 44 + max(i.height for i in views) + 50 + 44 + erow_h + M
cv = Image.new('RGBA', (W, H), BG)
d = ImageDraw.Draw(cv)
y = M
label(d, (M, y), 'Reference   heads/square/head_3views-8f8a55d6.png')
y += 44
cv.paste(ref_s, (M, y))
y += ref_s.height + 40
label(d, (M, y), 'Girl   heads/square/girl   front / side / back   (neutral face, hair from her sheet)')
y += 44
x = M
for im in views:
    cv.paste(im, (x, y), im)
    x += im.width + 30
y += max(i.height for i in views) + 50
label(d, (M, y), 'Girl   ten expressions')
y += 44
x = M
for name, im in zip(EXPR, ex):
    cv.paste(im, (x, y), im)
    d.text((x + 4, y + erow_h + 4), name, font=fs, fill=INK)
    x += ecell
cv.convert('RGB').save(OUT)
print('wrote', OUT, cv.size)
