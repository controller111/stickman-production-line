#!/usr/bin/env python3
"""f1_b07 — the WORLD shots.

His drawings are irregular shapes on a dark file margin, so every frame is built the same way:
a soft backdrop made from the drawing's own colours (so nothing dark can ever show), with the
sharp crop of the drawing laid over it through the drawing's own silhouette.
No two neighbouring shots come from the same drawing."""
import json, math, sys, subprocess, time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

FW, FH, FPS = 1080, 1920, 24

ART = {
    "street": "/downloads/1000275543-ed688263-94014ca6.jpg",
    "corner": "/downloads/1000275544-37e679aa-5f3062a9.jpg",
    "awning": "/downloads/1000275545-f37c6a4c-db7f97a6.jpg",
    "scale":  "/downloads/1000275546-5fd1845b-ea424a9c.jpg",
    "lamp":   "/downloads/1000275547-183ea2df-88771526.jpg",
}

_ART, _MASK, _BG = {}, {}, {}


def art(name):
    """his drawing, cut to its content rectangle"""
    if name not in _ART:
        a = np.asarray(Image.open(ART[name]).convert("RGB"))
        bright = a.max(2) > 42
        ys, xs = np.nonzero(bright)
        crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        _ART[name] = (Image.fromarray(crop), (crop.shape[0], crop.shape[1]))
    return _ART[name]


def silhouette(name):
    """the drawing's own ink, closed over the linework, feathered: everything outside it is margin"""
    if name not in _MASK:
        im, _ = art(name)
        m = (np.asarray(im).max(2) > 90).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            m = (lab == 1 + int(np.argmax(stats[1:, 4]))).astype(np.uint8)
        m = cv2.GaussianBlur(m * 255, (9, 9), 0)
        _MASK[name] = Image.fromarray(m, "L")
    return _MASK[name]


def dense(name):
    """the drawing's main mass: the largest connected piece of its own ink"""
    silhouette(name)
    m = (np.asarray(silhouette(name)) > 60).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(stats[1:, 4]))
    ys, xs = np.nonzero(lab == k)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def backdrop(name):
    """his drawing's main mass, blown up past the frame and thrown out of focus: one continuous
    image behind the sharp drawing, so the colours always match and there is no edge to see"""
    if name not in _BG:
        im, _ = art(name)
        im = im.crop(dense(name))
        k = max(FW / im.size[0], FH / im.size[1]) * 1.45
        bg = im.resize((int(im.size[0] * k) + 1, int(im.size[1] * k) + 1), Image.BILINEAR)
        x = (bg.size[0] - FW) // 2; y = (bg.size[1] - FH) // 2
        bg = bg.crop((x, y, x + FW, y + FH)).filter(ImageFilter.GaussianBlur(36))
        _BG[name] = ImageEnhance.Brightness(bg).enhance(0.95)
    return _BG[name]


def box(name, fx, fy, fw):
    im, (h, w) = art(name)
    cw = fw * w
    ch = cw * FH / FW
    if ch > h:
        ch = h; cw = ch * FW / FH
    x = min(max(0.0, fx * w), w - cw)
    y = min(max(0.0, fy * h), h - ch)
    return im, (x, y, cw, ch)


def shot_frame(name, spec, u):
    (fx0, fy0, fw0), (fx1, fy1, fw1) = spec
    fx = fx0 + (fx1 - fx0) * u; fy = fy0 + (fy1 - fy0) * u; fw = fw0 + (fw1 - fw0) * u
    im, (x, y, w, h) = box(name, fx, fy, fw)
    crop = im.crop((int(x), int(y), int(x + w), int(y + h))).resize((FW, FH), Image.BILINEAR)
    mask = silhouette(name).crop((int(x), int(y), int(x + w), int(y + h))).resize((FW, FH), Image.BILINEAR)
    return Image.composite(crop, backdrop(name), mask)


# ---------------------------------------------------------------- the scale and its dial
_SCALE = {}


def prop_rgba(name):
    a = np.asarray(Image.open(ART[name]).convert("RGB")).astype(np.float32)
    m = (a.max(2) > 42).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    al = cv2.GaussianBlur((m[y0:y1, x0:x1] * 255).astype(np.uint8), (5, 5), 0)
    return a[y0:y1, x0:x1], al


def scale_scene():
    if not _SCALE:
        back = backdrop("corner").resize((FW * 2, FH * 2), Image.BILINEAR)
        rgb, al = prop_rgba("scale")
        k = 0.72 * FH / rgb.shape[0]
        sp = Image.fromarray(rgb.astype(np.uint8)).resize((int(rgb.shape[1] * k), int(rgb.shape[0] * k)), Image.LANCZOS)
        ma = Image.fromarray(al).resize(sp.size, Image.LANCZOS)
        px, py = int(back.size[0] * 0.50 - rgb.shape[1] * k / 2), int(back.size[1] * 0.16)
        back.paste(sp, (px, py), ma)
        _SCALE["img"] = back
        sa = np.asarray(sp)
        bright = (sa.min(2) > 226) & (sa.max(2) > 240)
        ys, xs = np.nonzero(bright)
        _SCALE["dc"] = (px + float(xs.mean()), py + float(ys.mean()), float(np.sqrt(len(xs) / math.pi)))
    return _SCALE


def needle(img, cx, cy, r, angle_deg):
    d = ImageDraw.Draw(img)
    a = math.radians(angle_deg)
    L = r * 0.80
    w = max(2, int(round(r * 0.045)))
    d.line([(cx + L * math.sin(a), cy - L * math.cos(a)), (cx - r * 0.10 * math.sin(a), cy + r * 0.10 * math.cos(a))],
           fill=(20, 16, 18), width=w)
    d.ellipse([cx - w * 1.1, cy - w * 1.1, cx + w * 1.1, cy + w * 1.1], fill=(20, 16, 18))


def dial_frame(spec, u, ang):
    S = scale_scene(); im = S["img"].copy(); cx, cy, r = S["dc"]
    fw, dx, dy = spec if len(spec) == 3 else (spec[0], 0.0, 0.0)
    cx += dx * r; cy += dy * r
    needle(im, cx, cy, r, ang)
    cw = fw * r * 2 * 3.4
    ch = cw * FH / FW
    W_, H_ = im.size
    if ch > H_:
        ch = H_; cw = ch * FW / FH
    if cw > W_:
        cw = W_; ch = cw * FH / FW
    x = min(max(0.0, cx - cw / 2), W_ - cw); y = min(max(0.0, cy - ch / 2), H_ - ch)
    return im.crop((int(x), int(y), int(x + cw), int(y + ch))).resize((FW, FH), Image.BILINEAR)


def scene_frame(spec, u):
    S = scale_scene(); im = S["img"]
    W_, H_ = im.size
    cx, cy, r = S["dc"]
    f0, f1 = spec
    fw = f0 + (f1 - f0) * u
    cw = fw * W_; ch = cw * FH / FW
    if ch > H_:
        ch = H_; cw = ch * FW / FH
    x = min(max(0.0, cx - cw / 2), W_ - cw); y = min(max(0.0, cy + 0.45 * r - ch / 2), H_ - ch)
    return im.crop((int(x), int(y), int(x + cw), int(y + ch))).resize((FW, FH), Image.BILINEAR)


# ---------------------------------------------------------------- the shot list
SHOTS = [
    dict(t=(0.0, 5.5), k="street", s=((0.00, 0.00, 0.98), (0.10, 0.06, 0.78))),
    dict(t=(5.5, 8.5), k="scene", s=(0.60, 0.44)),
    dict(t=(8.5, 11.5), k="dial", s=(1.75, 0.0, 0.45), ndl=(0.0, 2.0)),
    dict(t=(11.5, 17.0), k="corner", s=((0.02, 0.00, 0.55), (0.06, 0.04, 0.46))),
    dict(t=(17.0, 23.2), k="awning", s=((0.00, 0.00, 0.55), (0.08, 0.03, 0.45))),
    dict(t=(23.2, 27.8), k="corner", s=((0.52, 0.52, 0.46), (0.60, 0.60, 0.38))),
    dict(t=(27.8, 40.0), k="street", s=((0.55, 0.05, 0.85), (0.25, 0.10, 0.70))),
    dict(t=(40.0, 49.6), k="corner", s=((0.08, 0.35, 0.80), (0.16, 0.45, 0.62))),
    dict(t=(49.6, 58.8), k="awning", s=((0.52, 0.62, 0.44), (0.58, 0.68, 0.36))),
    dict(t=(58.8, 72.8), k="street", s=((0.12, 0.15, 0.55), (0.16, 0.20, 0.46))),
    dict(t=(80.5, 84.6), k="corner", s=((0.30, 0.55, 0.34), (0.36, 0.60, 0.26))),
    dict(t=(84.6, 88.5), k="awning", s=((0.28, 0.02, 0.44), (0.34, 0.05, 0.36))),
    dict(t=(88.5, 94.0), k="corner", s=((0.15, 0.48, 0.60), (0.26, 0.56, 0.48))),
    dict(t=(94.0, 100.5), k="scene", s=(0.52, 0.44)),
    dict(t=(104.8, 110.6), k="corner", s=((0.20, 0.62, 0.55), (0.30, 0.68, 0.46))),
    dict(t=(124.7, 136.0), k="street", s=((0.28, 0.28, 0.62), (0.36, 0.34, 0.50))),
    dict(t=(136.0, 147.2), k="scene", s=(0.86, 0.62)),
    dict(t=(156.0, 159.4), k="street", s=((0.14, 0.18, 0.45), (0.16, 0.20, 0.40)), dark=0.74),
    dict(t=(160.6, 169.6), k="corner", s=((0.28, 0.06, 0.60), (0.34, 0.12, 0.50))),
    dict(t=(169.6, 174.3), k="awning", s=((0.10, 0.02, 0.40), (0.16, 0.05, 0.34))),
    dict(t=(174.3, 180.3), k="street", s=((0.18, 0.00, 0.72), (0.24, 0.04, 0.60))),
    dict(t=(186.0, 190.8), k="corner", s=((0.10, 0.10, 0.70), (0.20, 0.18, 0.56))),
    dict(t=(190.8, 201.3), k="scene", s=(0.76, 0.54)),
    dict(t=(201.3, 207.2), k="street", s=((0.20, 0.02, 0.68), (0.14, 0.00, 0.80))),
]


def frame_at(t):
    s = next((q for q in SHOTS if q["t"][0] <= t < q["t"][1]), None)
    if s is None:
        s = max(SHOTS, key=lambda q: q["t"][0] if q["t"][0] <= t else -1)
    u = min(1.0, max(0.0, (t - s["t"][0]) / max(1e-3, s["t"][1] - s["t"][0])))
    if s["k"] == "dial":
        im = dial_frame(s["s"], u, s["ndl"][0] + (s["ndl"][1] - s["ndl"][0]) * u)
    elif s["k"] == "scene":
        im = scene_frame(s["s"], u)
    else:
        im = shot_frame(s["k"], s["s"], u)
    if s.get("dark"):
        im = ImageEnhance.Brightness(im).enhance(s["dark"])
    return im, s


def dark_pixels(im, thr=8):
    return int((np.asarray(im).max(2) < thr).sum())


def check(per_shot=8, thr=8):
    worst = 0
    for s in SHOTS:
        n = 0
        for i in range(per_shot):
            t = s["t"][0] + (s["t"][1] - s["t"][0]) * (i + 0.5) / per_shot
            im, _ = frame_at(t)
            n = max(n, dark_pixels(im, thr))
        worst = max(worst, n)
        print(f"  {s['k']:8s} {s['t']} dark={n}", flush=True)
    print("WORST", worst, "PASS" if worst == 0 else "FAIL", flush=True)
    return worst


def sheet(path="/workspace/film/art/chk/world_sheet.png"):
    tiles = []
    for s in SHOTS:
        im, _ = frame_at((s["t"][0] + s["t"][1]) / 2)
        tiles.append(im.resize((240, 427)))
    cols = 6; rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (240 * cols, 427 * rows), (20, 16, 18))
    for i, im in enumerate(tiles):
        out.paste(im, (240 * (i % cols), 427 * (i // cols)))
    out.save(path); print("sheet", out.size)


def render(name="world_cut", start_idx=0, end_idx=None):
    out = f"/workspace/film/out/{name}.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out],
                            stdin=subprocess.PIPE)
    t0 = time.time(); n = 0
    for s in SHOTS[start_idx:end_idx]:
        for f in range(int(round(s["t"][0] * FPS)), int(round(s["t"][1] * FPS))):
            im, _ = frame_at(f / FPS)
            proc.stdin.write(im.tobytes()); n += 1
        print(f"  {s['k']} {s['t']} {time.time()-t0:.0f}s", flush=True)
    proc.stdin.close(); proc.wait()
    print("done", out, n, "frames", round(time.time() - t0), "s", flush=True)


def edge_score(im):
    """longest straight horizontal or vertical edge in the frame, as a fraction of the frame"""
    a = np.asarray(im).astype(np.int16)
    dv = np.abs(np.diff(a, axis=0)).max(2) > 14          # row-to-row steps
    dh = np.abs(np.diff(a, axis=1)).max(2) > 14          # column-to-column steps
    rv = (dv.mean(1)).max() if dv.size else 0.0
    rh = (dh.mean(0)).max() if dh.size else 0.0
    return float(max(rv, rh))


def edge_check(per_shot=6, lim=0.85):
    worst = 0.0
    for s in SHOTS:
        v = 0.0
        for i in range(per_shot):
            t = s["t"][0] + (s["t"][1] - s["t"][0]) * (i + 0.5) / per_shot
            im, _ = frame_at(t)
            v = max(v, edge_score(im))
        worst = max(worst, v)
        print(f"  {s['k']:8s} {s['t']} edge={v:.2f}", flush=True)
    print("WORST EDGE", round(worst, 2), "PASS" if worst < lim else "CHECK", flush=True)
    return worst


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sheet"
    if cmd == "sheet":
        sheet()
    elif cmd == "check":
        check()
    elif cmd == "edges":
        edge_check()
    else:
        render(cmd, int(sys.argv[2]) if len(sys.argv) > 2 else 0,
               int(sys.argv[3]) if len(sys.argv) > 3 else None)
