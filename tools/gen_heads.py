#!/usr/bin/env python3
"""Placeholder heads in the square-cast language, until his drawings arrive."""
import os
from PIL import Image, ImageDraw

OUT = "/workspace/film/heads"
os.makedirs(OUT, exist_ok=True)
INK = (26, 21, 18)
W, H = 720, 780


def base(skin=(255, 168, 96)):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # square cast face, slightly rounded
    d.rounded_rectangle([40, 60, W - 40, H - 30], radius=70, fill=skin, outline=INK, width=14)
    return img, d


def eyes(d, y=340, dx=150, r=62, pupil=26, lid=True):
    cx = W // 2
    for sx in (-1, 1):
        x = cx + sx * dx
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255), outline=INK, width=12)
        d.ellipse([x - pupil - 6, y - pupil, x + pupil + 6, y + pupil + 12], fill=INK)
        if lid:
            d.arc([x - r, y - r, x + r, y + r], 200, 340, fill=INK, width=10)


def brows(d, y=250, dx=150, w=90):
    cx = W // 2
    for sx in (-1, 1):
        x = cx + sx * dx
        d.line([(x - w, y + 8), (x + w, y - 10)], fill=INK, width=16)


def mouth(d, y=590, w=90, curve=10):
    cx = W // 2
    d.arc([cx - w, y - curve, cx + w, y + curve * 2], 200, 340, fill=INK, width=14)


def hair_top(d, colour=(28, 24, 22), spikes=0, fringe=True):
    if spikes:
        pts = [(30, 190)]
        n = 7
        for i in range(n + 1):
            x = 30 + (W - 60) * i / n
            y = 60 if i % 2 == 0 else 130
            pts.append((x, y))
        pts.append((W - 30, 190))
        d.polygon(pts, fill=colour)
        d.line(pts, fill=INK, width=12)
    else:
        d.rounded_rectangle([30, 50, W - 30, 200], radius=60, fill=colour)
        d.line([(30, 196), (W - 30, 196)], fill=INK, width=10)
    if fringe:
        d.rectangle([30, 150, W - 30, 196], fill=colour)


def hijab(d, cloth=(96, 74, 120)):
    d.rounded_rectangle([10, 30, W - 10, H + 40], radius=120, fill=cloth, outline=INK, width=14)
    d.ellipse([95, 150, W - 95, 720], fill=(255, 190, 130), outline=INK, width=12)


def save(img, name):
    img.save(f"{OUT}/{name}.png")
    print("wrote", name)


# mother: hijab, calm eyes, closed mouth
img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
hijab(d)
eyes(d, y=380, dx=140, r=56)
brows(d, y=290, dx=140, w=76)
d.arc([W // 2 - 80, 560, W // 2 + 80, 640], 200, 340, fill=INK, width=13)
save(img, "mother")

# sister: child, ponytail, bigger eyes
img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.ellipse([40, 60, W - 40, H - 30], fill=(255, 186, 130), outline=INK, width=14)
hair_top(d, colour=(40, 30, 26), spikes=0)
d.ellipse([W - 130, 190, W - 40, 330], fill=(40, 30, 26), outline=INK, width=12)
eyes(d, y=370, dx=132, r=64)
brows(d, y=278, dx=132, w=70)
mouth(d, y=580, w=70)
save(img, "sister")

# brother: small boy, spiky hair, wide eyes
img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([40, 60, W - 40, H - 30], radius=70, fill=(255, 176, 112), outline=INK, width=14)
hair_top(d, colour=(36, 28, 24), spikes=1)
eyes(d, y=350, dx=140, r=62)
brows(d, y=262, dx=140, w=74)
mouth(d, y=575, w=80)
save(img, "brother")

# shopkeeper: moustache, cap
img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([40, 60, W - 40, H - 30], radius=70, fill=(240, 160, 96), outline=INK, width=14)
hair_top(d, colour=(52, 44, 38), spikes=0)
eyes(d, y=350, dx=145, r=56)
brows(d, y=268, dx=145, w=82)
d.rectangle([W // 2 - 110, 520, W // 2 + 110, 560], fill=(50, 42, 36))
d.arc([W // 2 - 90, 560, W // 2 + 90, 650], 200, 340, fill=INK, width=13)
save(img, "keeper")

# a plain "extra" face for crowd/background only
img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([40, 60, W - 40, H - 30], radius=70, fill=(238, 172, 112), outline=INK, width=14)
hair_top(d, colour=(60, 50, 44), spikes=0)
eyes(d, y=355, dx=142, r=56)
brows(d, y=272, dx=142, w=80)
mouth(d, y=580, w=86)
save(img, "extra")
