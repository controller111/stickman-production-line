#!/usr/bin/env python3
"""f1 on his production line: master_body side/front bodies, his five set images, his heads."""
import json, math, os, sys, subprocess, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, "/workspace/film")
sys.path.insert(0, "/downloads/phase10/master_body")
import film as F
from masterbody import spec as specmod, kit, walk, rig, heads
from front_body import FrontBody

FW, FH = 1080, 1920
PW = 1400                      # plate width: room for a camera pan
FPS = 24
F.SCRIM = F.scrim()
ART = "/downloads"
SPEC = "/downloads/phase10/characters/master-body/spec.md"
HEADS = "/workspace/film/heads"

SETS = {
    "street": f"{ART}/1000275543-ed688263-94014ca6.jpg",
    "corner": f"{ART}/1000275544-37e679aa-5f3062a9.jpg",
    "awning": f"{ART}/1000275545-f37c6a4c-db7f97a6.jpg",
    "scale":  f"{ART}/1000275546-5fd1845b-ea424a9c.jpg",
    "lamp":   f"{ART}/1000275547-183ea2df-88771526.jpg",
}


def keyed(path):
    im = Image.open(path).convert("RGB")
    a = np.array(im).astype(np.uint8)
    alpha = np.clip((a.max(axis=2).astype(np.int16) - 10) * 12, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([a, alpha]), "RGBA")


def base_row(im):
    a = np.array(im.convert("RGB"))
    return int(np.nonzero(a.max(axis=2).max(axis=1) > 14)[0].max()) + 1


def sky(w, h):
    top = np.array([46, 34, 56]); mid = np.array([196, 108, 66]); bot = np.array([242, 196, 128])
    rows = []
    for y in range(h):
        u = y / (h - 1)
        c = top + (mid - top) * min(1.0, u / 0.55) if u < 0.55 else mid + (bot - mid) * ((u - 0.55) / 0.45)
        rows.append(c)
    return Image.fromarray(np.repeat(np.array(rows, np.uint8)[:, None, :], w, axis=1), "RGB")


def plate(setname, zoom=1.12):
    """his art, his ground at the bottom edge, wide enough to pan"""
    raw = Image.open(SETS[setname])
    sc = zoom
    st = keyed(SETS[setname]).resize((int(raw.size[0] * sc), int(raw.size[1] * sc)), Image.LANCZOS)
    top = max(0, int(base_row(raw) * sc) - FH)
    left = max(0, (st.size[0] - PW) // 2)
    cut = st.crop((left, top, left + PW, top + FH))
    bg = sky(PW, FH)
    bg.paste(cut, (0, 0), cut)
    return bg


_PLATES = {}


def get_plate(name):
    if name not in _PLATES:
        _PLATES[name] = plate(name)
    return _PLATES[name]


_PROP = {}


def prop(name):
    if name not in _PROP:
        im = keyed(SETS[name])
        b = base_row(Image.open(SETS[name]))
        _PROP[name] = (im, b)
    return _PROP[name]


def paste_prop(bg, name, cx, bottom, height):
    im, b = prop(name)
    w = int(im.size[0] * height / b)
    im2 = im.crop((0, 0, im.size[0], b)).resize((w, int(height)), Image.LANCZOS)
    bg.paste(im2, (int(cx - w / 2), int(bottom - height)), im2)


def head_scaled(src, out_png):
    """his head, sized by his ratio (head width 0.225 H) measured on the ink, with the neck anchor"""
    im = Image.open(src).convert("RGBA")
    a = np.array(im)
    ys, xs = np.nonzero(a[..., 3] > 8)
    wb = float(xs.max() - xs.min() + 1)
    sc = (0.225 * walk.HP) / wb
    im = im.resize((max(1, int(im.size[0] * sc)), max(1, int(im.size[1] * sc))), Image.LANCZOS)
    nx = (xs.min() + 0.42 * (xs.max() - xs.min())) * sc
    ny = (ys.max() - 0.005 * (ys.max() - ys.min() + 1)) * sc
    im.save(out_png)
    json.dump({"neck": [float(nx), float(ny)]}, open(out_png.replace(".png", ".json"), "w"))
    return out_png


BOY_SIDE = "/downloads/characters/casts/square/spiky/head/side.png"
BOY_FRONT = "/downloads/characters/casts/square/spiky/expressions/00_neutral.png"


def build_cast():
    S = specmod.load(SPEC)
    K = kit.build(S, walk.HP)
    side = head_scaled(BOY_SIDE, f"{HEADS}/boy_side.png")
    front = head_scaled(BOY_FRONT, f"{HEADS}/boy_front.png")
    side_body = walk.Body(S, K, side)
    front_body = FrontBody(front)
    return S, K, side_body, front_body


def draw_side(canvas, body, x, base_y, h, t, moving, phase):
    k = h / walk.WORLD_H
    A = 1.0 if moving else 0.0
    pose = walk.leg_pose(phase, A)
    pose.update(walk.arm_walk(phase, A))
    low, _ = body.lowest(pose)
    T = rig.world_transforms(body.list, body.pose_with_rest(pose), (0.0, -low))
    for piece in body.list:
        R, piv, _ = T[piece.name]
        rig.draw(canvas, piece, R, (x + piv[0] * k, base_y + piv[1] * k), k)


def shadow(frame, x, y, w):
    sh = Image.new("RGBA", (int(w), int(w * 0.16)), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([0, 0, sh.size[0] - 1, sh.size[1] - 1], fill=(58, 38, 22, 130))
    sh = sh.filter(ImageFilter.GaussianBlur(4))
    frame.paste(sh, (int(x - sh.size[0] / 2), int(y - sh.size[1] * 0.55)), sh)


# ---------------------------------------------------------------- shot plan
# view: "side" walks in profile, "front" faces the camera
SHOTS = [
    dict(t=(0.0, 12.0), set="street", cam=(160, 0), view="side", walk=True,
         x=(240, 300), h=780, y=1620),
    dict(t=(12.0, 26.0), set="corner", cam=(120, 60), view="front", walk=False,
         x=(700, 700), h=820, y=1660, scale=(300, 1900, 760)),
    dict(t=(26.0, 44.0), set="street", cam=(240, 0), view="side", walk=True,
         x=(260, 300), h=760, y=1620),
    dict(t=(44.0, 62.0), set="street", cam=(60, 0), view="front", walk=False,
         x=(560, 560), h=860, y=1660),
    dict(t=(62.0, 84.0), set="corner", cam=(200, 80), view="side", walk=True,
         x=(220, 300), h=770, y=1640, scale=(300, 1900, 740)),
    dict(t=(84.0, 104.0), set="street", cam=(300, 0), view="side", walk=True,
         x=(280, 320), h=750, y=1630),
    dict(t=(104.0, 124.0), set="corner", cam=(80, 150), view="front", walk=False,
         x=(740, 740), h=830, y=1670, scale=(340, 1900, 700)),
    dict(t=(124.0, 144.0), set="street", cam=(180, 0), view="side", walk=True,
         x=(240, 290), h=760, y=1620),
    dict(t=(144.0, 162.0), set="corner", cam=(260, 180), view="front", walk=False,
         x=(620, 620), h=790, y=1660, scale=(300, 1900, 700)),
    dict(t=(162.0, 180.0), set="street", cam=(100, 0), view="side", walk=True,
         x=(250, 300), h=760, y=1620),
    dict(t=(180.0, 198.0), set="corner", cam=(120, 60), view="front", walk=False,
         x=(700, 700), h=880, y=1680, scale=(300, 1900, 780)),
    dict(t=(198.0, 207.25), set="street", cam=(220, 0), view="front", walk=False,
         x=(620, 620), h=840, y=1650),
]


def render(t_start, t_end, out_name):
    T = json.load(open("/workspace/film/timing1n.json"))
    caps, duration = T["captions"], T["duration"]
    S, K, side_body, front_body = build_cast()
    t_end = min(t_end, duration)
    f0, f1 = int(round(t_start * FPS)), int(round(t_end * FPS))
    out = f"/workspace/film/out/{out_name}.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    ci = 0
    t0 = time.time()
    for f in range(f0, f1):
        t = f / FPS
        s = next((q for q in SHOTS if q["t"][0] <= t < q["t"][1]), SHOTS[-1])
        u = (t - s["t"][0]) / max(1e-3, s["t"][1] - s["t"][0])
        bg = get_plate(s["set"]).copy()
        if s.get("scale"):
            paste_prop(bg, "scale", *s["scale"])
        cx = int(s["cam"][0] + (s["cam"][1] - s["cam"][0]) * u)
        frame = bg.crop((cx, 0, cx + FW, FH)).convert("RGB")
        x = s["x"][0] + (s["x"][1] - s["x"][0]) * u
        shadow(frame, x, s["y"], s["h"] * 0.34)
        canvas = np.zeros((FH, FW, 4), np.float32)
        if s["view"] == "side":
            draw_side(canvas, side_body, x, s["y"], s["h"], t, s["walk"], (t * 1.85) % 1.0)
        else:
            front_body.draw(canvas, (x, s["y"]), s["h"] / walk.WORLD_H, t)
        arr = np.asarray(frame, np.float32)
        a = canvas[..., 3:4] / 255.0
        frame = Image.fromarray(np.clip(canvas[..., :3] * a + arr * (1 - a), 0, 255).astype(np.uint8))
        while ci < len(caps) and t >= caps[ci]["end"]:
            ci += 1
        if ci < len(caps) and caps[ci]["start"] <= t < caps[ci]["end"]:
            frame.paste(F.SCRIM, (0, FH - 520), F.SCRIM)
            img = F.caption_image(caps[ci]["text"])
            frame.paste(img, (0, 0), img)
        proc.stdin.write(frame.tobytes())
        if (f - f0) % 240 == 0:
            print(f"  {out_name} {f-f0}/{f1-f0} {time.time()-t0:.0f}s", flush=True)
    proc.stdin.close(); proc.wait()
    print("done", out, round(time.time() - t0), "s", flush=True)
    return out


if __name__ == "__main__":
    a, b, name = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    render(a, b, name)
