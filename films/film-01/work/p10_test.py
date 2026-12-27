#!/usr/bin/env python3
"""15-second test: his spiky head and his old-man head on the phase-10 body, in our set."""
import sys, json, math, subprocess
sys.path.insert(0, "/workspace/film")
import numpy as np
from PIL import Image, ImageDraw
import art, film as F
import p10_film as P
import dress_fig as DF

FW, FH = F.FW, F.FH
FPS = 24
F.SCRIM = F.scrim()

plate = F.plate("market_dusk", lambda: art.market((F.PW, F.PH), dusk=True, seed=5))
GY = 1620
YX, Y_H = 470, 900
OX, O_H = 980, 880
CAM = (60, 140, 140, 110)

T = json.load(open("/workspace/film/timing1n.json"))
caps = [(c["start"], c["end"], c["text"]) for c in T["captions"] if c["start"] < 15.0]

young = P.actor("B")
old = P.actor("T")

out = "/workspace/film/out/p10_test.mp4"
cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
       "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-",
       "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

N = 15 * FPS
for f in range(N):
    t = f / FPS
    u = t / 15.0
    cx = int(CAM[0] + (CAM[2] - CAM[0]) * u)
    cy = int(CAM[1] + (CAM[3] - CAM[1]) * u)
    frame = plate.crop((cx, cy, cx + FW, cy + FH)).convert("RGB")
    d = ImageDraw.Draw(frame, "RGBA")
    for x, h in ((YX, Y_H), (OX, O_H)):
        d.ellipse([x - cx - h * 0.15, GY - cy - h * 0.028, x - cx + h * 0.15, GY - cy + h * 0.012],
                  fill=(40, 32, 24, 44))
    arr = np.array(frame, dtype=np.uint8)

    walk_t = 5.0
    if t < walk_t:
        yx = YX - 210 + (210 * t / walk_t)
        young.motion = DF.mot("walk_side")
        phase = (t * 1.9) % 1.0
    else:
        yx = YX
        young.motion = DF.mot("stand_side")
        phase = 0.60 + 0.014 * math.sin(t * 1.5)
    P.set_skin(young.skin)
    young.draw(arr, (int(yx - cx), int(GY - cy)), Y_H, phase)

    old.motion = DF.mot("stand_side")
    P.set_skin(old.skin)
    old.draw(arr, (int(OX - cx), int(GY - cy + 2)), O_H, 0.60 + 0.012 * math.sin(t * 1.4))

    frame = Image.fromarray(arr)
    for a, b, txt in caps:
        if a <= t < b:
            frame.paste(F.SCRIM, (0, FH - 520), F.SCRIM)
            img = F.caption_image(txt)
            frame.paste(img, (0, 0), img)
            break
    proc.stdin.write(frame.tobytes())
proc.stdin.close()
proc.wait()
print("wrote", out)
