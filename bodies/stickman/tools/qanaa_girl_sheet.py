#!/usr/bin/env python3
"""One image: the girl's head front/side/back and her ten expressions, next to the bare square head
sheet she is built from, so the head can be checked against the reference at a glance."""
import os, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
GIRL = os.path.join(REPO, 'heads', 'square', 'girl')
REF = os.path.join(REPO, 'heads', 'square', 'head_3views-8f8a55d6.png')
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONTB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
BG = (246, 245, 241)


def load(p):
    return Image.open(p).convert('RGBA')


def fit(im, h):
    w = int(round(im.width * h / float(im.height)))
    return im.resize((w, h), Image.LANCZOS)


def main():
    ref = load(REF)
    views = [load(os.path.join(GIRL, '%s.png' % v)) for v in ('front', 'side', 'back')]
    expr_paths = sorted(glob.glob(os.path.join(GIRL, '0[0-9]_*.png')))
    expr = [load(p) for p in expr_paths]
    expr_names = [os.path.basename(p)[:-4] for p in expr_paths]
    H1 = 430
    ref_s = fit(ref, H1)
    views_s = [fit(v, H1) for v in views]
    H2 = 300
    expr_s = [fit(e, H2) for e in expr]
    ft = ImageFont.truetype(FONT, 17); fb = ImageFont.truetype(FONTB, 24)
    pad = 26
    top_w = ref_s.width + sum(v.width for v in views_s) + pad * 6
    bot_w = sum(e.width for e in expr_s) + 12 * (len(expr_s) + 1)
    W = max(top_w, bot_w) + 40
    H = 40 + 26 + H1 + 60 + 26 + H2 + 40 + 40
    sheet = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(sheet)
    d.text((22, 16), 'Reference  heads/square/head_3views-8f8a55d6.png', fill=(30, 30, 30), font=fb)
    x = 22; y = 52
    sheet.paste(ref_s, (x, y), ref_s); x += ref_s.width + pad
    for v, im in zip(('front', 'side', 'back'), views_s):
        sheet.paste(im, (x, y), im)
        d.text((x + 4, y - 22), v.upper(), fill=(90, 90, 90), font=ft)
        x += im.width + pad
    y2 = y + H1 + 70
    d.text((22, y2 - 40), 'Girl  heads/square/girl  (10 expressions, front)', fill=(30, 30, 30), font=fb)
    x = 22
    for e, im in zip(expr_names, expr_s):
        sheet.paste(im, (x, y2), im)
        d.text((x + 4, y2 + im.height + 6), e, fill=(70, 70, 70), font=ft)
        x += im.width + 12
    out = '/downloads/girl_head_sheet.png'
    sheet.save(out)
    print('wrote', out, sheet.size)


if __name__ == '__main__':
    main()
