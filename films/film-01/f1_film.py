#!/usr/bin/env python3
"""f1_b07 — the full cut: his sets (f1_stage) with the boy on them (stickman_engine body, his heads)."""
import json, sys, subprocess, time
import numpy as np
from PIL import Image
ROOT = "/workspace/stick/stickman_engine"
sys.path.insert(0, ROOT); sys.path.insert(0, "/workspace/film")
from stickman import pose, draw, motion
import stickman.head as headlib
import f1_stage as F
import film as FILM

FW, FH, FPS = F.FW, F.FH, F.FPS
ART = "/downloads/characters/casts/square/spiky"


def his_head(path):
    im = Image.open(path).convert("RGBA"); a = np.array(im)
    ys, xs = np.nonzero(a[..., 3] > 8)
    sc = (0.225 * 1200) / float(xs.max() - xs.min() + 1)
    im = im.resize((max(1, int(im.size[0] * sc)), max(1, int(im.size[1] * sc))), Image.LANCZOS)
    nx = (xs.min() + 0.42 * (xs.max() - xs.min())) * sc
    ny = (ys.max() - 0.005 * (ys.max() - ys.min() + 1)) * sc
    return np.asarray(im).astype(np.float32), (float(nx), float(ny))


HEAD = {"side": his_head(f"{ART}/head/side.png"),
        "back": his_head(f"{ART}/head/back.png"),
        "front": his_head(f"{ART}/expressions/00_neutral.png")}


def set_front(expr):
    HEAD["front"] = his_head(f"{ART}/expressions/{expr}.png")


def compose(view, mouth="closed"):
    img, neck = HEAD[view]
    return img, neck, 1200.0


headlib.compose = compose

WSIDE = motion.load("walk_slow"); WSIDE["period_s"] = motion.load("walk")["period_s"]
WFRONT = motion.load("walk")
OUTFIT = "base"

# the boy: the four appearances the narration carries (the hug needs his sister's drawn head)
BOY = [
    dict(t=(72.81, 80.50), set="scale_st", view="side", mot=WSIDE, expr=None,
         x=(320, 560), base=1758, h=700, step=1.0),
    dict(t=(100.53, 104.84), set="scale_st", view="side", mot=WSIDE, expr=None,
         x=(470, 585), base=1758, h=700, step=0.55),
    dict(t=(110.58, 124.67), set="scale_st", view="front", mot=WFRONT, expr="09_worried",
         x=(585, 585), base=1758, h=700, step=0.25),
    dict(t=(147.24, 156.00), set="scale_st", view="front", mot=WFRONT, expr="03_sad",
         x=(585, 585), base=1758, h=700, step=0.12),
    dict(t=(180.25, 186.03), set="scale_st", view="back", mot=WSIDE, expr=None,
         x=(505, 505), base=1758, h=700, step=0.0, pair=True),
    dict(t=(186.03, 190.80), set="scale_st", view="side", mot=WSIDE, expr=None,
         x=(500, 500), base=1758, h=700, step=0.10),
]
HOLD = []                      # the hug: held on the street until his sister's head exists


def boy_at(t):
    return next((b for b in BOY if b["t"][0] <= t < b["t"][1]), None)


def world_at(t):
    for a, b in HOLD:
        if a <= t < b:
            return a
    return t


_CAL = {}


def cal(view, h):
    k = (view, h)
    if k not in _CAL:
        img = np.zeros((FH, FW, 3), np.uint8)
        draw.character(img, pose.at(WSIDE, view, 0.0), OUTFIT, (FW // 2, FH // 2), h, "closed")
        rows = np.nonzero(img.max(2).max(1) > 12)[0]
        _CAL[k] = int(rows.max()) + 1 - FH // 2
    return _CAL[k]


_ST = {}


def stages():
    if not _ST:
        _ST.update(F.build())
    return _ST


def frame(t):
    b = boy_at(t)
    if b is None:
        im, s = F.frame_at(world_at(t))
        return im.convert("RGB")
    st = stages()[b["set"]]
    frame = st.crop((0, 0, FW, FH)).convert("RGB")
    u = (t - b["t"][0]) / max(1e-3, b["t"][1] - b["t"][0])
    x = b["x"][0] + (b["x"][1] - b["x"][0]) * u
    if b["expr"]:
        set_front(b["expr"])
    F_props = None
    FILM and None
    from f1_body import shadow
    shadow(frame, x, b["base"], b["h"] * 0.34)
    img = np.asarray(frame).copy()
    p = (t * b["step"] / b["mot"]["period_s"]) % 1.0
    if b.get("pair"):                                   # his sister, back to us, same body, smaller
        sh = int(b["h"] * 0.78)
        draw.character(img, pose.at(b["mot"], "back", p), OUTFIT,
                       (x + 78, b["base"] - cal("back", sh)), sh, "closed")
    draw.character(img, pose.at(b["mot"], b["view"], p), OUTFIT,
                   (x, b["base"] - cal(b["view"], b["h"])), b["h"], "closed")
    mag = np.zeros((FH, FW, 3), np.uint8); mag[:] = (255, 0, 255)
    if b.get("pair"):
        sh = int(b["h"] * 0.78)
        draw.character(mag, pose.at(b["mot"], "back", p), OUTFIT,
                       (x + 78, b["base"] - cal("back", sh)), sh, "closed")
    draw.character(mag, pose.at(b["mot"], b["view"], p), OUTFIT,
                   (x, b["base"] - cal(b["view"], b["h"])), b["h"], "closed")
    mask = (mag != np.array([255, 0, 255], np.uint8)).any(axis=2)
    if mask.any():
        ys, xs2 = np.nonzero(mask)
        lo, hi = xs2.min(), xs2.max()
        warm = np.array([255, 168, 92], np.float32)
        f = img.astype(np.float32)
        f[mask] = f[mask] * 0.86 + warm * 0.14                    # warm ambient over the body
        side = np.zeros_like(mask)
        side[ys, xs2] = xs2 > (lo + (hi - lo) * 0.55)             # the side facing his sun
        rim = mask & side
        f[rim] = f[rim] * 0.82 + warm * 0.18
        img = np.clip(f, 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def cap_img(text):
    """the script's line, sized so no line ends on a single orphan word"""
    for size in (50, 46, 42, 38):
        img = FILM.caption_image(text, size=size)
        lines = _lines(text, size)
        if len(lines) <= 2 and all(len(l.split()) > 1 for l in lines):
            return img
    return FILM.caption_image(text, size=40)


def _lines(text, size):
    from PIL import ImageFont, ImageDraw, Image
    font = ImageFont.truetype(FILM.art.FONT_CAP, size)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    lines, cur = [], ""
    for w in text.split():
        cand = (cur + " " + w).strip()
        if tmp.textlength(cand, font=font, direction="rtl") > 940 and cur:
            lines.append(cur); cur = w
        else:
            cur = cand
    if cur: lines.append(cur)
    return lines


def render(t0, t1, name, caps=True, outdir="/workspace/film/out"):
    T = json.load(open("/workspace/film/timing1n.json"))
    cps = T["captions"]; dur = T["duration"]
    if FILM.SCRIM is None:
        FILM.SCRIM = FILM.scrim()
    t1 = min(t1, dur)
    f0, f1 = int(round(t0 * FPS)), int(round(t1 * FPS))
    out = f"{outdir}/{name}.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                             "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    ci = 0
    t_start = time.time()
    for f in range(f0, f1):
        t = f / FPS
        im = frame(t)
        if caps:
            while ci < len(cps) and t >= cps[ci]["end"]:
                ci += 1
            if ci < len(cps) and cps[ci]["start"] <= t < cps[ci]["end"]:
                im.paste(FILM.SCRIM, (0, FH - 520), FILM.SCRIM)
                cimg = cap_img(cps[ci]["text"])
                im.paste(cimg, (0, 0), cimg)
        proc.stdin.write(im.tobytes())
        if (f - f0) % 240 == 0:
            print(f"  {name} {f-f0}/{f1-f0} {time.time()-t_start:.0f}s", flush=True)
    proc.stdin.close(); proc.wait()
    print("done", out, round(time.time() - t_start), "s", flush=True)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "seg":
        render(float(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    else:
        render(0.0, 207.24, "f1_full")
