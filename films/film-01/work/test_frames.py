import sys, json, math
sys.path.insert(0, "/workspace/film")
import numpy as np
from PIL import Image
import art, film
from film import plate, sprite, caption_image, scrim, FW, FH, PW, PH
import shots as S

which = sys.argv[1]
times = [float(x) for x in sys.argv[2].split(",")]
shots = {"1": S.V1, "2": S.V2, "3": S.V3, "4": S.V4}[which]
T = json.load(open(f"/workspace/film/timing{which}.json"))
units = T["units"]
caps = T["captions"]
for s in shots:
    u0, u1 = s["units"]
    s["t0"] = units[u0]["start"]; s["t1"] = units[u1]["end"]
shots[0]["t0"] = 0.0; shots[-1]["t1"] = T["duration"]

tiles = []
for t in times:
    si = 0
    while si + 1 < len(shots) and t >= shots[si]["t1"]:
        si += 1
    s = shots[si]
    span = max(1e-3, s["t1"] - s["t0"])
    u = min(1.0, max(0.0, (t - s["t0"]) / span))
    p = plate(s["plate"], s["build"])
    cx0, cy0, cx1, cy1 = s.get("cam", (0, 0, 0, 0))
    cx = int(cx0 + (cx1 - cx0) * u); cy = int(cy0 + (cy1 - cy0) * u)
    cx = max(0, min(PW - FW, cx)); cy = max(0, min(PH - FH, cy))
    frame = p.crop((cx, cy, cx + FW, cy + FH))
    for a in s.get("actors", []):
        ax = a["x"] + a.get("vx", 0.0) * (t - s["t0"])
        if "x1" in a:
            ax = min(ax, a["x1"]) if a.get("vx", 0) > 0 else max(ax, a["x1"])
        pose = a["pose"]
        if a.get("vx") and abs(ax - a.get("x1", ax)) < 1:
            pose = a.get("pose_end", "idle")
        fi = int((t * a.get("speed", 1.0) * 2.2) % 8)
        sp, ox, oy = sprite(a["char"], a.get("spec") or art.CHARS[a["char"]], pose, a.get("facing", 1),
                            a["h"], fi, 8, a.get("burn", False))
        frame.paste(sp, (int(ax + ox - cx), int(a["y"] + oy - cy)), sp)
    fx = s.get("fx")
    if fx in ("warm", "night", "dark"):
        arr = np.asarray(frame, dtype=np.float32)
        arr *= {"warm": np.array([1.06, 1.0, 0.9]), "night": np.array([0.86, 0.9, 1.06]),
                "dark": 0.72}[fx]
        frame = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    cap = None
    for c in caps:
        if c["start"] <= t < c["end"]:
            cap = c; break
    if cap:
        frame.paste(scrim(), (0, FH - 520), scrim())
        frame.paste(caption_image(cap["text"]), (0, 0), caption_image(cap["text"]))
    frame = frame.copy()
    from PIL import ImageDraw
    ImageDraw.Draw(frame).text((20, 20), f"{t:.0f}s  {s['plate']}", fill=(255, 0, 0))
    tiles.append(frame.resize((FW // 2, FH // 2), Image.LANCZOS))

cols = 4
rows = math.ceil(len(tiles) / cols)
sheet = Image.new("RGB", (FW // 2 * cols, FH // 2 * rows), (255, 255, 255))
for i, im in enumerate(tiles):
    sheet.paste(im, ((i % cols) * FW // 2, (i // cols) * FH // 2))
sheet.save(f"/workspace/film/art/stills_v{which}.png")
print("saved", sheet.size)
