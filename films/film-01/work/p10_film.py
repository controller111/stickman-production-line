#!/usr/bin/env python3
"""f1 on the phase-10 line: his heads on the master body, our sets, our captions."""
import sys, json, math, subprocess, time
sys.path.insert(0, "/workspace/film")
sys.path.insert(0, "/downloads/film/engine")
import numpy as np
from PIL import Image, ImageDraw
import art, film as F
import dress_fig as DF
import shots as S
import numpy as np2
from PIL import Image as _Im

# patch the phase-10 skin so the limbs match the face of the head that is on them
import importlib
_p10skin = importlib.import_module('p10engine.skin')
_p10dress = importlib.import_module('p10engine.dress')
WORLD_H = DF.WORLD_H


def face_colour(path):
    a = np2.array(_Im.open(path).convert("RGBA"))
    px = a.reshape(-1, 4)
    px = px[px[:, 3] > 200][:, :3]
    if len(px) == 0:
        return (255, 152, 32)
    r, g, b = px[:, 0].astype(int), px[:, 1].astype(int), px[:, 2].astype(int)
    skin = (r > 120) & (r - b > 45) & (g > 0.45 * r) & (g < 0.92 * r)
    keep = px[skin]
    if len(keep) < 200:
        keep = px[(px.min(axis=1) > 40) & (px.max(axis=1) < 250)]
    if len(keep) < 50:
        keep = px
    q = (keep // 8 * 8)
    cols, counts = np2.unique(q, axis=0, return_counts=True)
    return tuple(int(v) for v in cols[counts.argmax()])


def shade_of(rgb, k=0.86):
    return tuple(int(max(0, min(255, v * k))) for v in rgb)


def set_skin(rgb):
    sh = shade_of(rgb)
    _p10dress.SKIN = rgb; _p10dress.SHADE = sh; _p10dress.HAND = rgb
    _p10skin.SKIN = rgb; _p10skin.SHADE = sh; _p10skin.HAND = rgb; _p10skin.HAND_SH = shade_of(rgb, 0.8)

FW, FH = F.FW, F.FH
FPS = 24
F.SCRIM = F.scrim()

HEADS = "/workspace/film/heads"
CAST = {
    "boy":  dict(head="/downloads/characters/casts/square/spiky/expressions/00_neutral.png",
               heads=6.0, outfit="school_nobag", scale=1.0),
    "trader":  dict(head=f"{HEADS}/old_head_clean.png", heads=5.6, outfit="elder_nostaff", scale=1.0),
    "mother":  dict(head=f"{HEADS}/mother.png", heads=6.2, outfit="thobe_dark", scale=1.0),
    "sister":  dict(head=f"{HEADS}/sister.png", heads=5.2, outfit="dress_girl", scale=1.0),
    "brother":  dict(head=f"{HEADS}/brother.png", heads=5.2, outfit="base", scale=1.0),
    "keeper":  dict(head=f"{HEADS}/keeper.png", heads=6.0, outfit="farmer", scale=1.0),
}
_ACT = {}


import json as _json
_OUT = _json.load(open("/downloads/phase10/characters/master-body/outfits.json"))
OUTFITS = dict(_OUT, school_nobag=dict(_OUT["school"], back=None),
               elder_nostaff=dict(_OUT["elder"], hold=None, hat=None, face=None),
               thobe_dark=dict(_OUT["thobe"], robe="#3b3350", top="#3b3350", hat=None),
               dress_girl=dict(_OUT["thobe"], robe="#c86a86", top="#c86a86", hat=None))


def actor(key):
    a = _ACT.get(key)
    if a is None:
        c = CAST[key]
        outfit = OUTFITS.get(c["outfit"], c["outfit"])
        a = DF.Actor(c["head"], WORLD_H / c["heads"], outfit, "stand_side",
                     head_scale=c["scale"])
        a.skin = face_colour(c["head"])
        _ACT[key] = a
    return a


def render(t_start, t_end, out_name, timing_path="/workspace/film/timing1n.json"):
    t0 = time.time()
    T = json.load(open(timing_path))
    units, caps, duration = T["units"], T["captions"], T["duration"]
    shots = [dict(s) for s in S.V1]
    for s in shots:
        u0, u1 = s["units"]
        s["t0"] = s.get("t0", units[u0]["start"])
        s["t1"] = s.get("t1", units[u1]["end"])
    shots[0]["t0"] = 0.0
    shots[-1]["t1"] = duration
    t_end = min(t_end, duration)
    f0, f1 = int(round(t_start * FPS)), int(round(t_end * FPS))

    out = f"/workspace/film/out/{out_name}.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    si = 0
    while si + 1 < len(shots) and t_start >= shots[si]["t1"]:
        si += 1
    ci = 0
    while ci < len(caps) and t_start >= caps[ci]["end"]:
        ci += 1

    for f in range(f0, f1):
        t = f / FPS
        while si + 1 < len(shots) and t >= shots[si]["t1"]:
            si += 1
        s = shots[si]
        span = max(1e-3, s["t1"] - s["t0"])
        u = min(1.0, max(0.0, (t - s["t0"]) / span))
        p = F.plate(s["plate"], s["build"])
        cx0, cy0, cx1, cy1 = s.get("cam", (0, 0, 0, 0))
        cx = int(cx0 + (cx1 - cx0) * u)
        cy = int(cy0 + (cy1 - cy0) * u)
        cx = max(0, min(F.PW - FW, cx)); cy = max(0, min(F.PH - FH, cy))
        frame = p.crop((cx, cy, cx + FW, cy + FH)).convert("RGB")

        d = ImageDraw.Draw(frame, "RGBA")
        for a in s.get("actors", []):
            h = a["h"]
            ax = a["x"] + a.get("vx", 0.0) * (t - s["t0"])
            if "x1" in a:
                ax = min(ax, a["x1"]) if a.get("vx", 0) > 0 else max(ax, a["x1"])
            d.ellipse([ax - cx - h * 0.15, a["y"] - cy - h * 0.028,
                       ax - cx + h * 0.15, a["y"] - cy + h * 0.012], fill=(40, 32, 24, 44))
        arr = np.array(frame, dtype=np.uint8)
        for a in s.get("actors", []):
            h = a["h"]
            ax = a["x"] + a.get("vx", 0.0) * (t - s["t0"])
            if "x1" in a:
                ax = min(ax, a["x1"]) if a.get("vx", 0) > 0 else max(ax, a["x1"])
            if ax - cx < -h * 0.42 or ax - cx > FW + h * 0.42:
                continue
            moving = a.get("vx") and abs(ax - a.get("x1", ax)) > 1
            ac = actor(a["char"])
            set_skin(ac.skin)
            ac.motion = DF.mot("walk_side" if moving else "stand_side")
            ph = (t * 1.9) % 1.0 if moving else 0.60 + 0.012 * math.sin(t * 1.4 + a["x"])
            ac.draw(arr, (int(ax - cx), int(a["y"] - cy)), h, ph)
        frame = Image.fromarray(arr)
        if s.get("mirror"):
            frame = frame.transpose(Image.FLIP_LEFT_RIGHT)

        while ci < len(caps) and t >= caps[ci]["end"]:
            ci += 1
        if ci < len(caps) and caps[ci]["start"] <= t < caps[ci]["end"]:
            frame.paste(F.SCRIM, (0, FH - 520), F.SCRIM)
            img = F.caption_image(caps[ci]["text"])
            frame.paste(img, (0, 0), img)
        proc.stdin.write(frame.tobytes())
        if (f - f0) % 400 == 0:
            print(f"  {out_name} {f-f0}/{f1-f0} {time.time()-t0:.0f}s", flush=True)
    proc.stdin.close()
    proc.wait()
    print("done", out, round(time.time() - t0), "s", flush=True)
    return out


if __name__ == "__main__":
    a, b, name = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    render(a, b, name)
