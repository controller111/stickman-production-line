#!/usr/bin/env python3
"""Art library v2: warm paper, thick ink, flat colour, hand-drawn storybook sets."""
import math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

W, H = 1080, 1920
INK = (28, 23, 19)
INK2 = (52, 44, 36)

FONT_CAP = "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf"
FONT_CAP2 = "/usr/share/fonts/truetype/noto/NotoSansArabic-Black.ttf"

CREAM = (242, 233, 214)
PAPER = (238, 227, 205)


def _noise(w, h, seed, scale=3.0, coarse=0.0):
    rng = np.random.default_rng(seed)
    fine = rng.normal(0, scale, (h, w, 1)).astype(np.float32)
    if coarse:
        small = rng.normal(0, 1, (h // 48 + 2, w // 48 + 2)).astype(np.float32)
        sm = np.array(Image.fromarray(((small - small.min()) / max(1e-6, small.max() - small.min()) * 255)
                                      .astype(np.uint8)).resize((w, h), Image.BICUBIC), dtype=np.float32)
        fine = fine + (sm[..., None] - 128) * coarse
    return fine


def paper(w, h, base=PAPER, seed=7):
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[..., 0] = base[0]; arr[..., 1] = base[1]; arr[..., 2] = base[2]
    arr += _noise(w, h, seed, 3.4, 0.045)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def texture(img, amount=0.10, seed=3):
    """Multiply the drawn image with paper grain so fills are never flat."""
    w, h = img.size
    n = _noise(w, h, seed, 6.0, 0.0) / 255.0 * amount
    arr = np.asarray(img, dtype=np.float32) * (1.0 + n)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def vignette(img, strength=0.20):
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w / 2, h / 2
    r = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    v = np.clip(1 - strength * np.clip(r - 0.45, 0, 3) ** 1.3, 0.45, 1)[..., None]
    arr = np.asarray(img, dtype=np.float32) * v
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def sky(size, top, bottom, sun=None, moon=None, stars=0, seed=1):
    w, h = size
    img = Image.new("RGB", (1, h))
    px = img.load()
    for y in range(h):
        t = (y / max(1, h - 1)) ** 0.9
        px[0, y] = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
    img = img.resize((w, h))
    d = ImageDraw.Draw(img, "RGBA")
    if stars:
        rng = random.Random(seed)
        for _ in range(stars):
            x, y = rng.uniform(0, w), rng.uniform(0, h * 0.8)
            r = rng.uniform(2, 4.5)
            d.ellipse([x, y, x + r, y + r], fill=(250, 244, 220, 200))
    if sun:
        cx, cy, r = sun
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 216, 150))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=INK, width=6)
    if moon:
        cx, cy, r = moon
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(248, 242, 216), outline=INK, width=6)
        d.ellipse([cx - r * 0.45, cy - r * 0.5, cx + r * 0.15, cy + r * 0.1], fill=(228, 222, 198))
    return img


# ---------------------------------------------------------------- ink helpers
def L(d, p0, p1, w, col=INK):
    d.line([p0, p1], fill=col, width=int(max(1, w)))


def outline(d, pts, fill, width=8, col=INK):
    d.polygon(pts, fill=fill)
    d.line(list(pts) + [pts[0]], fill=col, width=int(width), joint="curve")


def box(d, b, fill, width=8, col=INK, r=0):
    if r:
        d.rounded_rectangle(b, radius=r, fill=fill, outline=col, width=int(width))
    else:
        d.rectangle(b, fill=fill, outline=col, width=int(width))


def ellipse(d, b, fill, width=7, col=INK):
    d.ellipse(b, fill=fill, outline=col, width=int(width))


def hatch(d, b, step=26, col=(60, 46, 34, 34), width=3, ang=52):
    x0, y0, x1, y1 = b
    dx = math.tan(math.radians(ang))
    y = y0
    while y < y1:
        xa = x0 + (y - y0) * dx
        d.line([(xa, y), (min(x1, xa + (y1 - y0) * dx), min(y1, y + (x1 - x0) * abs(dx) * 0 + (y1 - y0)))],
               fill=col, width=width)
        y += step


def crosshatch(d, b, step=22, col=(60, 46, 34, 30), width=2):
    hatch(d, b, step, col, width, 52)
    hatch(d, b, step, col, width, -52)


def limb(d, p0, p1, w, colour, ow=8):
    d.line([p0, p1], fill=INK, width=int(w + ow))
    d.line([p0, p1], fill=colour, width=int(w))
    for p in (p0, p1):
        d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=colour)


# ---------------------------------------------------------------- characters
CHARS = {
    "boy": dict(skin=(216, 170, 132), hair=(40, 32, 27), top=(198, 154, 76), bottom=(56, 64, 78),
                shoes=(40, 36, 34), style="spiky", build=1.0, hscale=1.0),
    "boy_teen": dict(skin=(216, 170, 132), hair=(40, 32, 27), top=(96, 120, 112), bottom=(58, 60, 70),
                     shoes=(40, 36, 34), style="spiky", build=1.0, hscale=1.0),
    "brother": dict(skin=(222, 178, 140), hair=(44, 34, 28), top=(104, 134, 104), bottom=(74, 72, 80),
                    shoes=(40, 36, 34), style="spiky", build=0.98, hscale=0.98),
    "sister": dict(skin=(226, 182, 144), hair=(48, 36, 30), top=(208, 132, 140), bottom=(198, 124, 134),
                   shoes=(56, 44, 44), style="pony", build=0.94, hscale=0.98),
    "mother": dict(skin=(214, 168, 130), hair=(60, 56, 58), top=(62, 60, 76), bottom=(62, 60, 76),
                   shoes=(46, 42, 42), style="hijab", build=1.0, hscale=1.0),
    "trader": dict(skin=(200, 158, 120), hair=(236, 232, 224), top=(178, 174, 162), bottom=(178, 174, 162),
                   shoes=(72, 64, 56), style="elder", build=0.96, hscale=1.0),
    "keeper": dict(skin=(208, 162, 122), hair=(46, 38, 32), top=(154, 130, 108), bottom=(66, 64, 68),
                   shoes=(44, 40, 38), style="short", build=1.06, hscale=1.0),
    "driver": dict(skin=(198, 154, 116), hair=(216, 212, 204), top=(74, 80, 94), bottom=(50, 50, 60),
                   shoes=(40, 36, 34), style="elder", build=1.0, hscale=1.0),
}


def _hair(d, sp, cx, cy, r, facing):
    st, col = sp["style"], sp["hair"]
    if st == "spiky":
        pts = [(cx - r * 1.00, cy - r * 0.12)]
        n = 7
        for i in range(n + 1):
            x = cx - r * 1.00 + (2.0 * r) * i / n
            y = cy - r * (0.30 if i % 2 == 0 else 1.18)
            pts.append((x, y))
        pts.append((cx + r * 1.00, cy - r * 0.12))
        d.polygon(pts, fill=col)
        d.line(pts, fill=INK, width=7, joint="curve")
        d.line([(cx - r * 1.00, cy - r * 0.12), (cx + r * 1.00, cy - r * 0.12)], fill=col, width=7)
    elif st == "short":
        d.chord([cx - r * 1.05, cy - r * 1.15, cx + r * 1.05, cy + r * 0.45], 180, 360, fill=col, outline=INK, width=7)
    elif st == "pony":
        d.chord([cx - r * 1.08, cy - r * 1.18, cx + r * 1.08, cy + r * 0.42], 180, 360, fill=col, outline=INK, width=7)
        d.ellipse([cx - r * 1.62 * facing - r * 0.3, cy - r * 0.05, cx - r * 1.62 * facing + r * 0.42, cy + r * 0.85],
                  fill=col, outline=INK, width=6)
    elif st == "elder":
        d.chord([cx - r * 1.02, cy - r * 1.1, cx + r * 1.02, cy + r * 0.4], 180, 360, fill=col, outline=INK, width=6)
    return


def draw_char(key_or_spec, pose="stand", phase=0.0, facing=1, height=700, burn=False, spec=None):
    sp = spec or (key_or_spec if isinstance(key_or_spec, dict) else CHARS[key_or_spec])
    h = height * sp["hscale"]
    w = h * 0.62
    pad = int(h * 0.20)
    sw, sh = int(w + pad * 2), int(h + pad * 0.9)
    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = sw / 2
    ground = sh - 6

    hr = h * 0.105
    head_cy = ground - h + hr * 1.35
    shoulder_y = head_cy + hr * 1.72
    hip_y = ground - h * 0.42
    torso_w = h * 0.093 * sp["build"]
    inkw = max(6, h * 0.0155)

    t = phase * 2 * math.pi
    swing = bob = 0.0
    if pose in ("walk", "run"):
        amp = 0.38 if pose == "walk" else 0.62
        swing = math.sin(t) * amp
        bob = -abs(math.sin(t * 2)) * h * 0.008
    elif pose == "idle":
        bob = math.sin(t) * h * 0.004
    lean = h * 0.03 if pose == "hunch" else 0.0

    shoulder_y += bob + lean
    hip_y += bob

    # shadow
    d.ellipse([cx - h * 0.16, ground - h * 0.022, cx + h * 0.16, ground + h * 0.012],
              fill=(40, 32, 24, 46))

    # legs
    for sgn, ph in ((1, swing), (-1, -swing)):
        kx = cx + sgn * h * 0.042 + ph * h * 0.055
        ky = hip_y + (ground - hip_y) * 0.5
        fx = cx + sgn * h * 0.05 + ph * h * 0.125
        fy = ground - h * 0.012 - max(0.0, ph) * h * 0.02
        limb(d, (cx + sgn * h * 0.038, hip_y), (kx, ky), h * 0.072, sp["bottom"], ow=inkw)
        limb(d, (kx, ky), (fx, fy), h * 0.066, sp["bottom"], ow=inkw)
        sx0, sx1 = sorted([fx - h * 0.055, fx + h * 0.055])
        d.ellipse([sx0, fy - h * 0.012, sx1 + h * 0.02, fy + h * 0.03],
                  fill=sp["shoes"], outline=INK, width=int(inkw * 0.85))

    # torso
    outline(d, [(cx - torso_w, shoulder_y + h * 0.008), (cx + torso_w, shoulder_y + h * 0.008),
                (cx + torso_w * 0.94, hip_y + h * 0.015), (cx - torso_w * 0.94, hip_y + h * 0.015)],
            sp["top"], width=inkw)

    # arms
    up = pose in ("point", "reach", "raise", "hold")
    for sgn, ph in ((1, -swing), (-1, swing)):
        sh = (cx + sgn * torso_w * 0.94, shoulder_y + h * 0.02)
        if sgn == facing and up:
            if pose == "point":
                el, hd = (cx + sgn * h * 0.15, shoulder_y - h * 0.02), (cx + sgn * h * 0.27, shoulder_y - h * 0.10)
            elif pose == "reach":
                el, hd = (cx + sgn * h * 0.16, shoulder_y + h * 0.10), (cx + sgn * h * 0.28, shoulder_y + h * 0.02)
            elif pose == "raise":
                el, hd = (cx + sgn * h * 0.10, shoulder_y - h * 0.10), (cx + sgn * h * 0.12, shoulder_y - h * 0.26)
            else:
                el, hd = (cx + sgn * h * 0.14, shoulder_y + h * 0.12), (cx + sgn * h * 0.06, shoulder_y + h * 0.22)
        else:
            el = (cx + sgn * (torso_w * 1.1) + ph * h * 0.06, shoulder_y + h * 0.14)
            hd = (cx + sgn * (torso_w * 1.05) + ph * h * 0.14, shoulder_y + h * 0.27)
        limb(d, sh, el, h * 0.056, sp["skin"], ow=inkw)
        limb(d, el, hd, h * 0.050, sp["skin"], ow=inkw)
        d.ellipse([hd[0] - h * 0.032, hd[1] - h * 0.032, hd[0] + h * 0.032, hd[1] + h * 0.032],
                  fill=sp["skin"], outline=INK, width=int(inkw * 0.8))

    # neck
    d.line([(cx, shoulder_y - h * 0.005), (cx, head_cy + hr * 0.75)], fill=sp["skin"], width=int(hr * 0.62))

    # head
    if sp["style"] == "hijab":
        ellipse(d, [cx - hr * 1.30, head_cy - hr * 1.30, cx + hr * 1.30, head_cy + hr * 1.30], sp["top"], width=inkw)
        d.polygon([(cx - hr * 1.18, head_cy + hr * 0.35), (cx - hr * 1.34, head_cy + hr * 1.95),
                   (cx + hr * 1.34, head_cy + hr * 1.95), (cx + hr * 1.18, head_cy + hr * 0.35)], fill=sp["top"])
        ellipse(d, [cx - hr * 0.78, head_cy - hr * 0.62, cx + hr * 0.78, head_cy + hr * 0.95], sp["skin"], width=inkw * 0.85)
    else:
        ellipse(d, [cx - hr, head_cy - hr, cx + hr, head_cy + hr * 1.06], sp["skin"], width=inkw)
        _hair(d, sp, cx, head_cy, hr, facing)
        if sp["style"] == "elder":
            d.chord([cx - hr * 0.92, head_cy + hr * 0.05, cx + hr * 0.92, head_cy + hr * 1.45], 0, 180,
                    fill=sp["hair"], outline=INK, width=int(inkw * 0.8))
            ellipse(d, [cx - hr * 0.45, head_cy + hr * 0.28, cx + hr * 0.45, head_cy + hr * 0.62],
                    sp["hair"], width=int(inkw * 0.6))

    # face
    ey = head_cy - hr * 0.04
    for exx in (cx + facing * hr * 0.33, cx - facing * hr * 0.20):
        d.ellipse([exx - hr * 0.095, ey - hr * 0.13, exx + hr * 0.095, ey + hr * 0.13], fill=INK)
        d.line([(exx - hr * 0.13, ey - hr * 0.30), (exx + hr * 0.13, ey - hr * 0.30)], fill=INK, width=int(inkw * 0.55))
    d.line([(cx + facing * hr * 0.02, ey + hr * 0.44), (cx + facing * hr * 0.34, ey + hr * 0.46)], fill=INK, width=int(inkw * 0.7))

    if burn:
        bx = cx + facing * torso_w * 0.98
        by = shoulder_y + h * 0.24
        d.ellipse([bx - h * 0.022, by - h * 0.018, bx + h * 0.028, by + h * 0.022],
                  fill=(198, 122, 96), outline=INK, width=int(inkw * 0.7))
    return img


# ---------------------------------------------------------------- sets
def _windows(d, x, y, w, h, n, floors, wall_dark, lit, seed, win_w=0.16, shutter=True):
    rng = random.Random(seed)
    ww = w * win_w
    wh = h / (floors + 2.0)
    for f in range(floors):
        for k in range(n):
            wx = x + w * (k + 0.5) / n - ww / 2
            wy = y + h * (f + 0.55) / (floors + 0.8)
            on = lit(f, k) if callable(lit) else bool(lit)
            box(d, [wx, wy, wx + ww, wy + wh], (250, 216, 138) if on else (206, 198, 184), width=6)
            L(d, (wx + ww / 2, wy), (wx + ww / 2, wy + wh), 5)
            if not on:
                crosshatch(d, (wx, wy, wx + ww, wy + wh), 18, (80, 66, 54, 34), 2)
            if shutter and rng.random() < 0.5:
                box(d, [wx - ww * 0.22, wy - wh * 0.08, wx - ww * 0.02, wy + wh * 1.02], (150, 132, 108), width=4)


def house(d, x, base_y, w, h, wall, floors=3, lit=None, seed=1, door=True, steps=True):
    box(d, [x, base_y - h, x + w, base_y], wall, width=9)
    # roof line
    L(d, (x - 14, base_y - h), (x + w + 14, base_y - h), 12, (120, 96, 78))
    L(d, (x - 14, base_y - h - 5), (x + w + 14, base_y - h - 5), 5)
    _windows(d, x, base_y - h, w, h, 2 if w < 260 else 3, floors, wall, lit, seed)
    if door:
        dw = w * 0.24
        dx = x + w * 0.5 - dw / 2
        box(d, [dx, base_y - h * 0.30, dx + dw, base_y], (128, 100, 76), width=7)
        L(d, (dx + dw * 0.5, base_y - h * 0.30), (dx + dw * 0.5, base_y), 4)
        if steps:
            box(d, [dx - 10, base_y - 8, dx + dw + 10, base_y + 14], (168, 152, 132), width=6)
    # laundry line
    if seed % 3 == 0:
        ly = base_y - h * 0.55
        L(d, (x + w * 0.1, ly), (x + w * 0.9, ly + 6), 4)
        for i in range(3):
            px = x + w * (0.25 + i * 0.22)
            box(d, [px, ly, px + w * 0.09, ly + h * 0.10], (232, 226, 210), width=3)


def street(size, sky_cols, walls, ground=(206, 190, 166), lit=None, lamp=False, bulbs=0,
           moon=None, sun=None, stars=0, seed=3, far=True):
    w, h = size
    img = paper(w, h, PAPER, seed)
    horizon = h * 0.56
    img.paste(sky((w, int(horizon)), sky_cols[0], sky_cols[1], sun=sun, moon=moon, stars=stars, seed=seed), (0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    if far:
        rng = random.Random(seed + 5)
        x = -20
        while x < w:
            bw = rng.uniform(w * 0.10, w * 0.18)
            bh = rng.uniform(h * 0.10, h * 0.20)
            d.rectangle([x, horizon - bh, x + bw, horizon], fill=(198, 184, 166, 255), outline=(120, 104, 88), width=3)
            x += bw + rng.uniform(6, 20)
    gy = h * 0.615
    rng = random.Random(seed)
    x = -10
    i = 0
    while x < w + 10:
        bw = rng.uniform(w * 0.20, w * 0.28)
        bh = rng.uniform(h * 0.42, h * 0.54)
        house(d, x, gy, bw, bh, walls[i % len(walls)], floors=3, lit=lit, seed=seed + i)
        x += bw + rng.uniform(-6, 18)
        i += 1
    # pavement
    d.rectangle([0, gy, w, h], fill=ground)
    L(d, (0, gy), (w, gy), 9)
    L(d, (0, gy + h * 0.045), (w, gy + h * 0.045), 5, (150, 134, 114))
    rng = random.Random(seed + 9)
    for k in range(26):
        px = rng.uniform(0, w)
        py = rng.uniform(gy + h * 0.06, h)
        rr = rng.uniform(6, 20)
        d.ellipse([px, py, px + rr * 1.6, py + rr * 0.5], fill=(150, 134, 114, 60))
    for k in range(0, int(w), 90):
        d.line([(k, gy + h * 0.05), (k - 60, h)], fill=(140, 122, 102, 46), width=5)
    if lamp:
        lx = w * 0.13
        L(d, (lx, gy + 26), (lx, gy - h * 0.30), 13)
        L(d, (lx, gy - h * 0.30), (lx + w * 0.055, gy - h * 0.30), 11)
        ellipse(d, [lx + w * 0.045, gy - h * 0.315, lx + w * 0.085, gy - h * 0.278], (252, 226, 158), width=5)
    if bulbs:
        bx = w * 0.60
        by = gy - h * 0.055
        for i2 in range(bulbs):
            x2 = bx + i2 * w * 0.062
            L(d, (x2, by - h * 0.035), (x2, by - h * 0.012), 4)
            ellipse(d, [x2 - w * 0.015, by - h * 0.030, x2 + w * 0.015, by + h * 0.002], (252, 228, 150), width=4)
    # kerb + street props
    L(d, (0, gy + h * 0.028), (w, gy + h * 0.028), 6, (150, 132, 110))
    rngp = random.Random(seed + 21)
    for k in range(3):
        px = w * (0.12 + k * 0.33) + rngp.uniform(-20, 20)
        py = gy + h * 0.02
        box(d, [px, py - h * 0.05, px + w * 0.045, py], (176, 138, 100), width=6)
        ellipse(d, [px - 4, py - h * 0.075, px + w * 0.045, py - h * 0.035], (96, 122, 92), width=6)
        L(d, (px + w * 0.022, py - h * 0.07), (px + w * 0.01, py - h * 0.13), 5, (80, 100, 78))
        ellipse(d, [px - w * 0.02, py - h * 0.155, px + w * 0.005, py - h * 0.125], (86, 110, 84), width=4)
    # a hand cart
    cxx = w * 0.74
    cyy = gy + h * 0.09
    L(d, (cxx, cyy - h * 0.06), (cxx + w * 0.14, cyy - h * 0.06), 9)
    L(d, (cxx, cyy - h * 0.06), (cxx + w * 0.01, cyy - h * 0.13), 8)
    ellipse(d, [cxx + w * 0.01, cyy - h * 0.045, cxx + w * 0.055, cyy], (120, 104, 88), width=6)
    ellipse(d, [cxx + w * 0.10, cyy - h * 0.045, cxx + w * 0.145, cyy], (120, 104, 88), width=6)
    img = texture(img, 0.09, seed)
    return vignette(img, 0.18)


def market(size, seed=5, dusk=True):
    w, h = size
    img = paper(w, h, (236, 224, 202), seed)
    img.paste(sky((w, int(h * 0.40)), (226, 176, 126) if dusk else (196, 210, 208),
                  (246, 220, 176) if dusk else (232, 228, 210)), (0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    gy = h * 0.60
    # shop backs
    box(d, [0, gy - h * 0.22, w, gy], (196, 174, 146), width=0)
    for i in range(4):
        dx = w * (0.03 + i * 0.26)
        box(d, [dx, gy - h * 0.19, dx + w * 0.17, gy], (146, 122, 98), width=6)
        crosshatch(d, (dx, gy - h * 0.19, dx + w * 0.17, gy), 30, (40, 30, 22, 30), 2)
    # awnings + counters
    for i in range(3):
        sx = w * (0.01 + i * 0.335)
        sw = w * 0.30
        ay = gy - h * 0.31
        outline(d, [(sx, ay), (sx + sw, ay - h * 0.015), (sx + sw + 14, ay + h * 0.055), (sx - 14, ay + h * 0.07)],
                (192, 106, 90), width=8)
        for k in range(4):
            x = sx + sw * k / 4
            outline(d, [(x, ay), (x + sw / 9, ay - h * 0.015), (x + sw / 9, ay + h * 0.062), (x, ay + h * 0.068)],
                    (228, 208, 182), width=5)
        L(d, (sx + 8, ay + h * 0.06), (sx + 8, gy + 6), 9)
        L(d, (sx + sw - 8, ay + h * 0.06), (sx + sw - 8, gy + 6), 9)
        box(d, [sx + 12, gy - h * 0.075, sx + sw - 12, gy], (166, 130, 92), width=7)
        for c in range(3):
            cx2 = sx + 26 + c * (sw - 60) / 3
            box(d, [cx2, gy - h * 0.095, cx2 + (sw - 80) / 3, gy - h * 0.072], (188, 150, 108), width=4)
    d.rectangle([0, gy, w, h], fill=(202, 186, 160))
    L(d, (0, gy), (w, gy), 9)
    for k in range(0, int(w), 80):
        d.line([(k, gy + 8), (k - 60, h)], fill=(140, 122, 102, 44), width=5)
    # wire + bulbs
    L(d, (0, h * 0.09), (w, h * 0.115), 4)
    for i in range(6):
        x = w * (0.10 + i * 0.165)
        y = h * (0.095 + i * 0.004)
        L(d, (x, y), (x, y + h * 0.028), 3)
        ellipse(d, [x - w * 0.013, y + h * 0.026, x + w * 0.013, y + h * 0.048], (250, 220, 150), width=4)
    img = texture(img, 0.09, seed + 2)
    return vignette(img, 0.20)


def room(size, wall=(224, 208, 186), floor=(176, 150, 120), seed=11, window=True,
         photo=False, sofa=False, bed=False, curtain=False, lamp=False):
    w, h = size
    img = paper(w, h, (240, 230, 214), seed)
    d = ImageDraw.Draw(img, "RGBA")
    fy = h * 0.70
    d.rectangle([0, 0, w, fy], fill=wall)
    d.rectangle([0, fy, w, h], fill=floor)
    L(d, (0, fy), (w, fy), 10)
    L(d, (0, fy + 26), (w, fy + 26), 5, (150, 126, 100))
    for k in range(0, int(w), 100):
        d.line([(k, fy + 26), (k - 70, h)], fill=(140, 118, 94, 42), width=5)
    if window:
        wx, wy, ww, wh = w * 0.07, h * 0.13, w * 0.28, h * 0.26
        box(d, [wx, wy, wx + ww, wy + wh], (204, 220, 222), width=8)
        L(d, (wx + ww / 2, wy), (wx + ww / 2, wy + wh), 6)
        L(d, (wx, wy + wh / 2), (wx + ww, wy + wh / 2), 6)
        # light shaft on floor
        d.polygon([(wx, wy + wh), (wx + ww, wy + wh), (wx + ww + w * 0.22, h), (wx - w * 0.02, h)],
                  fill=(255, 244, 214, 46))
    if photo:
        px, py, pw, ph = w * 0.60, h * 0.17, w * 0.16, h * 0.19
        box(d, [px - 10, py - 10, px + pw + 10, py + ph + 10], (122, 96, 68), width=7)
        box(d, [px, py, px + pw, py + ph], (208, 200, 188), width=5)
        cx, cy = px + pw / 2, py + ph * 0.40
        ellipse(d, [cx - pw * 0.19, cy - ph * 0.20, cx + pw * 0.19, cy + ph * 0.18], (182, 174, 162), width=5)
        outline(d, [(cx - pw * 0.32, py + ph * 0.97), (cx - pw * 0.20, cy + ph * 0.20),
                    (cx + pw * 0.20, cy + ph * 0.20), (cx + pw * 0.32, py + ph * 0.97)],
                (152, 146, 136), width=5)
    if sofa:
        sx, sy, sw2, sh2 = w * 0.50, fy - h * 0.13, w * 0.42, h * 0.12
        box(d, [sx, sy, sx + sw2, sy + sh2], (152, 124, 110), width=8, r=16)
        box(d, [sx + 12, sy - h * 0.025, sx + sw2 - 12, sy + h * 0.03], (170, 140, 124), width=7, r=14)
        L(d, (sx + sw2 * 0.5, sy), (sx + sw2 * 0.5, sy + sh2), 5)
    if bed:
        bx, by, bw2, bh2 = w * 0.42, fy - h * 0.12, w * 0.52, h * 0.11
        box(d, [bx, by, bx + bw2, by + bh2], (222, 214, 198), width=8, r=10)
        box(d, [bx, by - h * 0.02, bx + bw2 * 0.3, by + h * 0.03], (236, 232, 220), width=6, r=12)
        L(d, (bx + bw2 * 0.42, by), (bx + bw2 * 0.42, by + bh2), 4)
    if lamp:
        L(d, (w * 0.5, 0), (w * 0.5, h * 0.10), 4)
        outline(d, [(w * 0.46, h * 0.10), (w * 0.54, h * 0.10), (w * 0.57, h * 0.155), (w * 0.43, h * 0.155)],
                (250, 226, 160), width=6)
    img = texture(img, 0.09, seed)
    return vignette(img, 0.18)


def lift_hall(size, seed=21, night=False):
    w, h = size
    wall = (206, 196, 178) if not night else (120, 116, 116)
    img = paper(w, h, wall, seed)
    d = ImageDraw.Draw(img, "RGBA")
    fy = h * 0.78
    d.rectangle([0, fy, w, h], fill=(172, 148, 118) if not night else (104, 92, 80))
    L(d, (0, fy), (w, fy), 10)
    # tiles
    for y in range(int(h * 0.1), int(fy), 120):
        L(d, (0, y), (w, y), 3, (150, 140, 124, 90))
    for x in range(0, int(w), 150):
        L(d, (x, 0), (x, fy), 3, (150, 140, 124, 90))
    # lift doors
    lx, lw = w * 0.22, w * 0.34
    ly, lh = fy - h * 0.40, h * 0.40
    box(d, [lx, ly, lx + lw, ly + lh], (176, 186, 190), width=10)
    L(d, (lx + lw / 2, ly), (lx + lw / 2, ly + lh), 7)
    box(d, [lx + 14, ly + 14, lx + lw - 14, ly + 44], (150, 160, 166), width=5)
    # panel
    px = lx + lw + w * 0.035
    box(d, [px, ly + lh * 0.22, px + w * 0.08, ly + lh * 0.80], (196, 200, 202), width=7)
    for i in range(7):
        cy = ly + lh * 0.27 + i * lh * 0.068
        ellipse(d, [px + w * 0.014, cy, px + w * 0.048, cy + w * 0.034], (238, 234, 226), width=4)
    img = texture(img, 0.09, seed)
    return vignette(img, 0.2)


def corridor(size, seed=31, glow=True):
    w, h = size
    img = paper(w, h, (196, 184, 168), seed)
    d = ImageDraw.Draw(img, "RGBA")
    # perspective corridor
    vpx, vpy = w * 0.5, h * 0.46
    for k in range(4):
        t = k / 3.0
        x0 = -w * 0.2 + t * w * 0.36
        x1 = w * 1.2 - t * w * 0.36
        y0 = h * 0.05 + t * h * 0.34
        y1 = h * 0.95 - t * h * 0.34
        box(d, [x0, y0, x1, y1], (188 - k * 8, 176 - k * 8, 158 - k * 8), width=4)
    # far door
    dw, dh = w * 0.16, h * 0.24
    box(d, [vpx - dw / 2, vpy - dh * 0.15, vpx + dw / 2, vpy + dh * 0.85], (132, 106, 82), width=6)
    if glow:
        d.rectangle([vpx - dw / 2 + 6, vpy + dh * 0.78, vpx + dw / 2 - 6, vpy + dh * 0.85],
                    fill=(252, 226, 150))
        d.ellipse([vpx - w * 0.13, vpy + dh * 0.5, vpx + w * 0.13, vpy + dh * 1.5], fill=(252, 226, 150, 46))
    # floor perspective lines
    for k in range(6):
        d.line([(w * k / 5, h), (vpx, vpy + dh * 0.85)], fill=(120, 104, 88, 60), width=3)
    img = texture(img, 0.10, seed)
    return vignette(img, 0.26)


def bus_interior(size, seed=41, night=True):
    w, h = size
    img = paper(w, h, (188, 176, 158), seed)
    d = ImageDraw.Draw(img, "RGBA")
    # window band
    wy0, wy1 = h * 0.10, h * 0.46
    d.rectangle([0, wy0, w, wy1], fill=(46, 56, 74) if night else (198, 214, 216))
    # outside streaks
    rng = random.Random(seed)
    for k in range(9):
        y = rng.uniform(wy0 + 10, wy1 - 10)
        d.line([(rng.uniform(0, w * 0.6), y), (rng.uniform(w * 0.4, w), y)],
               fill=(120, 140, 160, 70), width=rng.randint(3, 7))
    # window frames
    for k in range(3):
        x = w * (0.02 + k * 0.33)
        box(d, [x, wy0, x + w * 0.31, wy1], None, width=9)
    # ceiling + floor
    d.rectangle([0, 0, w, wy0], fill=(206, 198, 182))
    d.rectangle([0, wy1, w, h], fill=(150, 140, 126))
    L(d, (0, wy1), (w, wy1), 9)
    # seats
    for k in range(2):
        sx = w * (0.05 + k * 0.5)
        box(d, [sx, wy1 + h * 0.05, sx + w * 0.30, wy1 + h * 0.30], (128, 96, 84), width=8, r=14)
        box(d, [sx + 8, wy1 + h * 0.005, sx + w * 0.30 - 8, wy1 + h * 0.09], (140, 106, 92), width=7, r=12)
    # handrail
    L(d, (w * 0.06, h * 0.03), (w * 0.94, h * 0.03), 9)
    for k in range(4):
        L(d, (w * (0.12 + k * 0.24), h * 0.03), (w * (0.12 + k * 0.24), wy0 + 6), 6)
    img = texture(img, 0.10, seed)
    return vignette(img, 0.22)


def hospital(size, seed=51):
    w, h = size
    img = paper(w, h, (218, 222, 218), seed)
    d = ImageDraw.Draw(img, "RGBA")
    fy = h * 0.72
    d.rectangle([0, 0, w, fy], fill=(216, 220, 214))
    d.rectangle([0, fy, w, h], fill=(186, 190, 186))
    L(d, (0, fy), (w, fy), 9)
    for x in range(0, int(w), 160):
        L(d, (x, 0), (x, fy), 3, (160, 168, 162, 110))
    # bed
    bx, by = w * 0.16, fy - h * 0.10
    box(d, [bx, by, bx + w * 0.56, by + h * 0.10], (232, 234, 230), width=8, r=12)
    box(d, [bx + w * 0.02, by - h * 0.05, bx + w * 0.18, by + h * 0.01], (244, 246, 242), width=6, r=14)
    L(d, (bx + 10, by + h * 0.10), (bx + 10, h), 8)
    L(d, (bx + w * 0.56 - 10, by + h * 0.10), (bx + w * 0.56 - 10, h), 8)
    # curtain
    for k in range(6):
        x = w * (0.78 + k * 0.035)
        d.line([(x, 0), (x + 10, fy)], fill=(150, 178, 176, 160), width=12)
    img = texture(img, 0.09, seed)
    return vignette(img, 0.2)


# ---------------------------------------------------------------- prop plates (close shots)
def plate_scale(size, seed=61, dx=0, dial_top=0.30, dial_r=0.20):
    """The old market scale on a crate, seen close."""
    w, h = size
    img = paper(w, h, (226, 214, 190), seed)
    d = ImageDraw.Draw(img, "RGBA")
    # back wall of the market end
    d.rectangle([0, 0, w, h * 0.62], fill=(186, 166, 140))
    for y in range(0, int(h * 0.62), 140):
        L(d, (0, y), (w, y), 3, (150, 130, 108, 90))
    d.rectangle([0, h * 0.62, w, h], fill=(198, 182, 156))
    L(d, (0, h * 0.62), (w, h * 0.62), 9)
    # crate
    cw, ch = w * 0.46, h * 0.16
    cx, cy = w * 0.5 - cw / 2, h * 0.62
    box(d, [cx, cy, cx + cw, cy + ch], (172, 134, 94), width=9)
    L(d, (cx + 10, cy + ch * 0.35), (cx + cw - 10, cy + ch * 0.35), 5)
    L(d, (cx + 10, cy + ch * 0.70), (cx + cw - 10, cy + ch * 0.70), 5)
    # scale: base, column, dial
    bx, by = w * 0.5 + dx, cy
    box(d, [bx - w * 0.16, by - h * 0.035, bx + w * 0.16, by], (108, 108, 112), width=8, r=8)
    L(d, (bx, by - h * 0.035), (bx, by - h * dial_top), 12)
    # dial
    dw = w * dial_r
    ellipse(d, [bx - dw, by - h * dial_top - dw * 1.1, bx + dw, by - h * dial_top + dw * 0.9], (238, 232, 216), width=10)
    for k in range(11):
        a = math.pi * (0.15 + 0.70 * k / 10)
        x0 = bx - math.cos(a) * dw * 0.82
        y0 = by - h * dial_top - math.sin(a) * dw * 0.82
        x1 = bx - math.cos(a) * dw * 0.66
        y1 = by - h * dial_top - math.sin(a) * dw * 0.66
        L(d, (x0, y0), (x1, y1), 5)
    # needle
    L(d, (bx, by - h * dial_top), (bx + dw * 0.35, by - h * dial_top - dw * 0.55), 7, (150, 60, 48))
    ellipse(d, [bx - 12, by - h * dial_top - 12, bx + 12, by - h * dial_top + 12], (150, 60, 48), width=5)
    # platform
    box(d, [bx - w * 0.26, by - h * 0.075, bx + w * 0.26, by - h * 0.035], (128, 126, 122), width=8)
    # the paper note
    px, py = bx + w * 0.10, by - h * 0.11
    d.polygon([(px, py), (px + w * 0.16, py - h * 0.012), (px + w * 0.155, py + h * 0.055), (px - 6, py + h * 0.062)],
              fill=(240, 234, 216), outline=INK)
    for k in range(4):
        yy = py + h * 0.008 + k * h * 0.013
        d.line([(px + 8, yy), (px + w * 0.13, yy + 3)], fill=(70, 60, 52, 170), width=3)
    # abandoned small things around the base
    ellipse(d, [cx + 10, cy + ch * 0.1, cx + 46, cy + ch * 0.1 + 18], (120, 92, 68), width=5)
    ellipse(d, [cx + cw - 60, cy + ch * 0.25, cx + cw - 24, cy + ch * 0.25 + 18], (190, 170, 110), width=5)
    img = texture(img, 0.10, seed)
    return vignette(img, 0.22)


def plate_panel(size, lit=7, seed=71):
    """Close on the lift button panel."""
    w, h = size
    img = paper(w, h, (200, 192, 176), seed)
    d = ImageDraw.Draw(img, "RGBA")
    for y in range(0, h, 160):
        L(d, (0, y), (w, y), 4, (150, 140, 124, 90))
    for x in range(0, w, 190):
        L(d, (x, 0), (x, h), 4, (150, 140, 124, 90))
    pw, ph = w * 0.42, h * 0.52
    px, py = w * 0.5 - pw / 2, h * 0.5 - ph / 2
    box(d, [px, py, px + pw, py + ph], (198, 202, 204), width=12, r=18)
    for i in range(7):
        cy = py + ph * 0.10 + i * ph * 0.125
        on = i < lit
        ellipse(d, [px + pw * 0.30, cy, px + pw * 0.70, cy + pw * 0.40],
                (236, 232, 224) if on else (150, 148, 144), width=8)
        if on:
            d.ellipse([px + pw * 0.38, cy + pw * 0.08, px + pw * 0.62, cy + pw * 0.32], fill=(252, 214, 120))
    img = texture(img, 0.09, seed)
    return vignette(img, 0.24)


def plate_bulbs(size, states=(1, 1, 0), seed=81):
    """Close on the lintel above a door: a row of lamps, some out."""
    w, h = size
    img = paper(w, h, (206, 192, 172), seed)
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, w, h * 0.30], fill=(150, 128, 106))
    d.rectangle([0, h * 0.30, w, h], fill=(176, 156, 132))
    # door frame
    box(d, [w * 0.20, h * 0.42, w * 0.80, h], (128, 100, 78), width=12)
    box(d, [w * 0.24, h * 0.46, w * 0.76, h], (146, 116, 90), width=8)
    # lintel wire
    L(d, (w * 0.10, h * 0.36), (w * 0.90, h * 0.36), 6)
    for i, on in enumerate(states):
        x = w * (0.30 + i * 0.20)
        L(d, (x, h * 0.36), (x, h * 0.40), 5)
        col = (250, 222, 140) if on else (120, 118, 112)
        ellipse(d, [x - w * 0.045, h * 0.395, x + w * 0.045, h * 0.475], col, width=7)
        if on:
            d.ellipse([x - w * 0.09, h * 0.36, x + w * 0.09, h * 0.51], fill=(252, 226, 150, 50))
    img = texture(img, 0.10, seed)
    return vignette(img, 0.24)


def plate_bus(size, night=True, seed=91, distance=0.0):
    """The school bus on the street, headlights on."""
    w, h = size
    img = street((w, h), ((28, 36, 56), (60, 72, 96)) if night else ((196, 210, 210), (238, 230, 210)),
                 [(96, 92, 98), (86, 82, 90)], seed=seed, moon=(w * 0.78, h * 0.10, 44) if night else None,
                 stars=30 if night else 0, lit=(lambda f, k: (f + k) % 3 == 0) if night else False)
    d = ImageDraw.Draw(img, "RGBA")
    gy = h * 0.66
    bw = w * (0.52 - distance * 0.18)
    bh = bw * 0.46
    bx = w * 0.5 - bw / 2
    by = gy - bh
    # body
    box(d, [bx, by, bx + bw, by + bh], (206, 168, 72), width=11, r=14)
    # roof
    box(d, [bx + bw * 0.06, by - bh * 0.12, bx + bw * 0.94, by + bh * 0.06], (196, 158, 66), width=9, r=10)
    # windows
    for i in range(3):
        wx = bx + bw * (0.12 + i * 0.26)
        box(d, [wx, by + bh * 0.14, wx + bw * 0.20, by + bh * 0.46],
            (250, 224, 150) if night else (206, 220, 222), width=7)
    # door
    box(d, [bx + bw * 0.80, by + bh * 0.14, bx + bw * 0.93, by + bh * 0.82], (180, 146, 60), width=7)
    # wheels
    for i in range(2):
        cxw = bx + bw * (0.22 + i * 0.46)
        ellipse(d, [cxw - bh * 0.20, by + bh * 0.80, cxw + bh * 0.20, by + bh * 1.18], (44, 42, 44), width=8)
        ellipse(d, [cxw - bh * 0.08, by + bh * 0.92, cxw + bh * 0.08, by + bh * 1.06], (150, 144, 136), width=4)
    # headlights
    ellipse(d, [bx + bw * 0.03, by + bh * 0.62, bx + bw * 0.11, by + bh * 0.78], (252, 236, 180), width=6)
    d.polygon([(bx + bw * 0.02, by + bh * 0.70), (0, by + bh * 1.05), (0, by + bh * 1.35)],
              fill=(252, 232, 170, 40))
    img = texture(img, 0.10, seed)
    return vignette(img, 0.26)
