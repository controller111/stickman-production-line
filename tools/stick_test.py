#!/usr/bin/env python3
"""15 s test on HIS street with the stickman_engine body: his exported heads swapped in through the
engine's own head pipeline (stickman.head.compose), bare body, engine ink weight untouched."""
import json, sys, subprocess, time
import numpy as np, cv2
from PIL import Image
ROOT = "/workspace/stick/stickman_engine"
sys.path.insert(0, ROOT); sys.path.insert(0, "/workspace/film")
from stickman import pose, draw, motion
import stickman.head as headlib
import f1_body as B

FW, FH, FPS = B.FW, B.FH, B.FPS
ART = "/downloads/characters/casts/square/spiky/head"


def his_head(path):
    im = Image.open(path).convert("RGBA"); a = np.array(im)
    ys, xs = np.nonzero(a[..., 3] > 8)
    sc = (0.225 * 1200) / float(xs.max() - xs.min() + 1)
    im = im.resize((max(1, int(im.size[0] * sc)), max(1, int(im.size[1] * sc))), Image.LANCZOS)
    nx = (xs.min() + 0.42 * (xs.max() - xs.min())) * sc
    ny = (ys.max() - 0.005 * (ys.max() - ys.min() + 1)) * sc
    return np.asarray(im).astype(np.float32), (float(nx), float(ny))


SRC = {"side": f"{ART}/side.png", "front": "/downloads/characters/casts/square/spiky/expressions/00_neutral.png", "back": f"{ART}/back.png"}
HEADS = {v: his_head(SRC[v]) for v in SRC}


def compose(view, mouth="closed"):
    img, neck = HEADS[view]
    return img, neck, 1200.0


headlib.compose = compose                      # the engine draws HIS head through its own head_item

WSIDE = motion.load("walk_slow"); WSIDE["period_s"] = motion.load("walk")["period_s"]
WFRONT = motion.load("walk")
OUTFIT = "base"                                # bare: no outfit layer


def ink_bottom(view, mot, p, hpx):
    img = np.zeros((FH, FW, 3), np.uint8)
    draw.character(img, pose.at(mot, view, p), OUTFIT, (FW // 2, FH // 2), hpx, "closed")
    rows = np.nonzero(img.max(2).max(1) > 12)[0]
    return int(rows.max()) + 1 - FH // 2


SHOTS = [
    dict(t=(0.0, 9.0), view="side", mot=WSIDE, cam=(140, 300), x=(300, 620), h=780, y=1620),
    dict(t=(9.0, 15.0), view="front", mot=WFRONT, cam=(220, 220), x=(620, 620), h=800, y=1650),
]


def render(t0, t1, name):
    f0, f1 = int(round(t0 * FPS)), int(round(t1 * FPS))
    out = f"/workspace/film/out/{name}.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out],
                            stdin=subprocess.PIPE)
    cal = {}
    t_start = time.time()
    for f in range(f0, f1):
        t = f / FPS
        s = next(q for q in SHOTS if q["t"][0] <= t < q["t"][1])
        u = (t - s["t"][0]) / max(1e-3, s["t"][1] - s["t"][0])
        key = (s["view"], s["h"])
        if key not in cal:
            cal[key] = ink_bottom(s["view"], s["mot"], 0.0, s["h"])
        bg = B.get_plate("street")
        cx = int(s["cam"][0] + (s["cam"][1] - s["cam"][0]) * u)
        frame = bg.crop((cx, 0, cx + FW, FH)).convert("RGB")
        x = s["x"][0] + (s["x"][1] - s["x"][0]) * u
        B.shadow(frame, x, s["y"], s["h"] * 0.34)
        img = np.asarray(frame).copy()
        p = (t / s["mot"]["period_s"]) % 1.0
        draw.character(img, pose.at(s["mot"], s["view"], p), OUTFIT,
                       (x, s["y"] - cal[key]), s["h"], "closed")
        proc.stdin.write(img.tobytes())
        if (f - f0) % 48 == 0:
            print(f"  {name} {f-f0}/{f1-f0} {time.time()-t_start:.0f}s", flush=True)
    proc.stdin.close(); proc.wait()
    print("done", out, round(time.time() - t_start), "s", flush=True)


if __name__ == "__main__":
    render(float(sys.argv[1]), float(sys.argv[2]), sys.argv[3])
