#!/usr/bin/env python3
"""Film engine: plates + characters + Arabic captions -> vertical mp4."""
import json, math, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, "/workspace/film")
import art

FPS = 24
FW, FH = 1080, 1920
PW, PH = 1400, 2400          # plate size (oversampled for camera moves)
PLATE_DIR = "/workspace/film/plates"
OUT_DIR = "/workspace/film/out"
os.makedirs(PLATE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

_plates = {}
_plate_order = []


def plate(name, builder):
    if name in _plates:
        return _plates[name]
    path = f"{PLATE_DIR}/{name}.png"
    if os.path.exists(path):
        img = Image.open(path).convert("RGB")
    else:
        img = builder()
        img.save(path)
    _plates[name] = img
    _plate_order.append(name)
    while len(_plate_order) > 4:
        old = _plate_order.pop(0)
        if old != name:
            _plates.pop(old, None)
    return img


# ---------------------------------------------------------------- captions
def caption_image(text, font_path=art.FONT_CAP, size=50, max_w=940, right=1030,
                  bottom=1842, max_lines=2):
    font = ImageFont.truetype(font_path, size)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    words = text.split()
    lines, cur = [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        if tmp.textlength(cand, font=font, direction="rtl") > max_w and cur:
            lines.append(cur); cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        # merge overflow into last allowed line
        keep = lines[:max_lines - 1]
        keep.append(" ".join(lines[max_lines - 1:]))
        lines = keep
    lh = int(size * 1.34)
    img = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    y = bottom - lh * (len(lines) - 1)
    for ln in lines:
        d.text((right, y), ln, font=font, fill=(250, 245, 232), anchor="rs", direction="rtl",
               stroke_width=8, stroke_fill=(18, 14, 11))
        y += lh
    return img


def scrim():
    h = 520
    img = Image.new("RGBA", (FW, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i in range(h):
        a = int(150 * (i / h) ** 1.8)
        d.line([(0, i), (FW, i)], fill=(8, 6, 4, a))
    return img


SCRIM = None


# ---------------------------------------------------------------- actors
_spr = {}


def sprite(key, spec, pose, facing, height, frame, frames, burn):
    k = (key, pose, facing, height, frame, burn)
    s = _spr.get(k)
    if s is None:
        img = art.draw_char(spec, pose=pose, phase=frame / frames, facing=facing, height=height, burn=burn)
        bb = img.getbbox() or (0, 0, img.width, img.height)
        ox = bb[0] - img.width // 2
        oy = bb[1] - img.height
        s = (img.crop(bb), ox, oy)
        if len(_spr) > 130:
            for kk in list(_spr.keys())[:60]:
                _spr.pop(kk, None)
        _spr[k] = s
    return s


# ---------------------------------------------------------------- render
def render(idx, shots, timing_path=None, out_name=None, log=print, t_start=0.0, t_end=None,
           audio=True):
    t0 = time.time()
    T = json.load(open(timing_path or f"/workspace/film/timing{idx}.json"))
    duration = T["duration"]
    caps = [dict(c, img=None) for c in T["captions"]]
    units = T["units"]
    t_end = duration if t_end is None else min(t_end, duration)
    f0 = int(round(t_start * FPS))
    f1 = int(round(t_end * FPS))
    out = f"{OUT_DIR}/{out_name or f'v{idx}'}.mp4"
    audio_path = f"/workspace/film/audio/v{idx}.m4a"

    # shot timing from unit ranges
    for s in shots:
        u0, u1 = s["units"]
        s["t0"] = units[u0]["start"]
        s["t1"] = units[u1]["end"]
    shots[0]["t0"] = 0.0
    shots[-1]["t1"] = duration

    global SCRIM
    if SCRIM is None:
        SCRIM = scrim()

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-"]
    if audio:
        cmd += ["-i", audio_path, "-c:a", "aac", "-b:a", "160k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    si = 0
    while si + 1 < len(shots) and t_start >= shots[si]["t1"]:
        si += 1
    ci = 0
    while ci < len(caps) and t_start >= caps[ci]["end"]:
        ci += 1
    written = 0
    for f in range(f0, f1):
        t = f / FPS
        while si + 1 < len(shots) and t >= shots[si]["t1"]:
            si += 1
            _spr.clear()
        s = shots[si]
        span = max(1e-3, s["t1"] - s["t0"])
        u = min(1.0, max(0.0, (t - s["t0"]) / span))
        plate_img = plate(s["plate"], s["build"])

        cx0, cy0, cx1, cy1 = s.get("cam", (0, 0, 0, 0))
        cx = int(cx0 + (cx1 - cx0) * u)
        cy = int(cy0 + (cy1 - cy0) * u)
        cx = max(0, min(PW - FW, cx)); cy = max(0, min(PH - FH, cy))
        frame = plate_img.crop((cx, cy, cx + FW, cy + FH))

        # actors
        for a in s.get("actors", []):
            ax = a["x"] + a.get("vx", 0.0) * (t - s["t0"])
            if "x1" in a:
                ax = min(ax, a["x1"]) if a.get("vx", 0) > 0 else max(ax, a["x1"])
            pose = a["pose"]
            if a.get("vx") and abs(ax - a.get("x1", ax)) < 1:
                pose = a.get("pose_end", "idle")
            speed = a.get("speed", 1.0)
            frames = 8
            fi = int((t * speed * 2.2) % frames)
            sp, ox, oy = sprite(a["char"], a.get("spec") or art.CHARS[a["char"]], pose,
                                a.get("facing", 1), a["h"], fi, frames, a.get("burn", False))
            px = int(ax + ox - cx)
            py = int(a["y"] + oy - cy)
            if -sp.width < px < FW and -sp.height < py < FH:
                frame.paste(sp, (px, py), sp)

        # fx
        fx = s.get("fx")
        if fx:
            arr = np.asarray(frame, dtype=np.float32)
            if fx == "night":
                arr *= np.array([0.86, 0.90, 1.06])
            elif fx == "warm":
                arr *= np.array([1.06, 1.00, 0.90])
            elif fx == "dark":
                arr *= 0.72
            elif fx == "flicker":
                k = 0.80 + 0.18 * (0.5 + 0.5 * math.sin(t * 7.3)) + 0.05 * math.sin(t * 21.0)
                arr *= k
            frame = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        # captions
        while ci < len(caps) and t >= caps[ci]["end"]:
            ci += 1
        if ci < len(caps) and caps[ci]["start"] <= t < caps[ci]["end"]:
            if caps[ci]["img"] is None:
                caps[ci]["img"] = caption_image(caps[ci]["text"])
            frame.paste(SCRIM, (0, FH - 520), SCRIM)
            frame.paste(caps[ci]["img"], (0, 0), caps[ci]["img"])
        elif ci < len(caps) and t < caps[ci]["start"]:
            pass

        proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
        written += 1
        if written % 400 == 0:
            log(f"  v{idx} {written}/{f1-f0} {time.time()-t0:.0f}s")

    proc.stdin.close()
    proc.wait()
    log(f"v{idx} part done {out} in {time.time()-t0:.0f}s")
    return out, t_end - t_start


def stitch(idx, parts, out_name=None):
    out = f"{OUT_DIR}/{out_name or f'v{idx}'}.mp4"
    lst = f"/tmp/list{idx}.txt"
    with open(lst, "w") as fh:
        for p in parts:
            fh.write(f"file '{p}'\n")
    tmp = f"/tmp/joined{idx}.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat",
                    "-safe", "0", "-i", lst, "-c", "copy", tmp], check=True)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", tmp,
                    "-i", f"/workspace/film/audio/v{idx}.m4a", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "160k", "-shortest", "-movflags", "+faststart", out], check=True)
    return out
