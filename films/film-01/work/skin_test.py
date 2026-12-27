#!/usr/bin/env python3
"""15 s test on his street: the standard body with the engine's skin (one continuous limb, no rings,
hand in the body colour), his head through the neck anchor. Side head walking, front body for the turn."""
import json, sys, subprocess, time
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, "/downloads/phase10"); sys.path.insert(0, "/downloads/phase10/master_body"); sys.path.insert(0, "/workspace/film")
from engine import side, front_back as fb, motion as M, skin as SK
from masterbody import walk, kit, rig
import f1_body as B

SK.HAND = SK.SKIN; SK.HAND_SH = SK.SHADE          # hand redrawn in the body colour, not orange
FW, FH, FPS = B.FW, B.FH, B.FPS

S, _ = side.build()
K = kit.build(S, walk.HP)
BODY = walk.Body(S, K, f"{B.HEADS}/boy_side.png")   # his side head + the measured neck anchor
FRONT_HEAD = np.asarray(Image.open(f"{B.HEADS}/boy_front.png").convert("RGBA")).astype(np.float32)
FRONT_HEAD[..., :3] *= FRONT_HEAD[..., 3:4] / 255.0
FJ = json.load(open(f"{B.HEADS}/boy_front.json"))
HEAD = (FRONT_HEAD, {"neck": tuple(FJ["neck"]), "pixels_per_H": 1200})
V = fb.View("front")
MOT = M.load("walk")

LIMB = {"thigh", "shin", "upper_arm", "forearm", "hand"}


def draw_side_skin(canvas, x, base_y, h, phase, moving):
    k = h / walk.WORLD_H; A = 1.0 if moving else 0.0
    pose = walk.leg_pose(phase, A); pose.update(walk.arm_walk(phase, A))
    low, _ = BODY.lowest(pose)
    T = rig.world_transforms(BODY.list, BODY.pose_with_rest(pose), (0.0, -low))
    at = lambda p: (x + p[0] * k, base_y + p[1] * k)
    L = BODY.spec["lengths"]; pieces = side.kit_pieces(BODY)
    def W_(n, ln):
        img, org = pieces[n]; return SK.widths(img, org, ln * walk.HP)
    def sprite(name):
        p = BODY.P[name]; R, piv, _ = T[name]; rig.draw(canvas, p, R, at(piv), k)
    def leg(s):
        sprite("foot_" + s)
        SK.limb(canvas, at(T["thigh_" + s][1]), at(T["shin_" + s][1]), at(T["foot_" + s][1]),
                W_("thigh", L["thigh"]), W_("shin", L["shin"]), h)
    def arm(s):
        SK.limb(canvas, at(T["upper_arm_" + s][1]), at(T["forearm_" + s][1]), at(T["hand_" + s][1]),
                W_("upper_arm", L["upper_arm"]), W_("forearm", L["forearm"]), h)
        SK.hand(canvas, at(T["hand_" + s][1]), at(T["forearm_" + s][1]), 1.0 if s == "n" else -1.0, h)
    arm("f"); leg("f"); leg("n"); sprite("torso"); sprite("head"); arm("n")


SHOTS = [
    dict(t=(0.0, 6.0), view="side", cam=(140, 240), x=(300, 560), h=780, y=1620),
    dict(t=(6.0, 9.0), view="side", cam=(240, 300), x=(560, 700), h=780, y=1620),
    dict(t=(9.0, 15.0), view="front", cam=(220, 220), x=(620, 620), h=800, y=1650),
]


def render(t0, t1, name):
    f0, f1 = int(round(t0 * FPS)), int(round(t1 * FPS))
    out = f"/workspace/film/out/{name}.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out],
                            stdin=subprocess.PIPE)
    t_start = time.time()
    for f in range(f0, f1):
        t = f / FPS
        s = next(q for q in SHOTS if q["t"][0] <= t < q["t"][1])
        u = (t - s["t"][0]) / max(1e-3, s["t"][1] - s["t"][0])
        bg = B.get_plate("street").copy()
        cx = int(s["cam"][0] + (s["cam"][1] - s["cam"][0]) * u)
        frame = bg.crop((cx, 0, cx + FW, FH)).convert("RGB")
        x = s["x"][0] + (s["x"][1] - s["x"][0]) * u
        B.shadow(frame, x, s["y"], s["h"] * 0.34)
        arr = np.asarray(frame, np.float32)
        if s["view"] == "side":
            canvas = np.zeros((FH, FW, 4), np.float32)
            draw_side_skin(canvas, x, s["y"], s["h"], (t * 1.85) % 1.0, True)
            a = canvas[..., 3:4] / 255.0
            frame = Image.fromarray(np.clip(canvas[..., :3] + arr * (1 - a), 0, 255).astype(np.uint8))
        else:
            bob = 2.0 * np.sin(2 * np.pi * t / 4.0)
            fig, legs, met = V.figure(MOT, 0.0, head=HEAD, skin=True)
            kf = s["h"] / 660.0
            big = cv2.resize(fig, (int(fig.shape[1] * kf), int(fig.shape[0] * kf)), interpolation=cv2.INTER_AREA)
            ox = int(round(x - 300 * kf)); oy = int(round(s["y"] + bob - 755 * kf))
            H_, W_ = big.shape[:2]
            x0, y0 = max(0, ox), max(0, oy); x1, y1 = min(FW, ox + W_), min(FH, oy + H_)
            sub = big[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            a = sub[..., 3:4] / 255.0
            arr[y0:y1, x0:x1] = sub[..., :3] + arr[y0:y1, x0:x1] * (1 - a)
            frame = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        proc.stdin.write(frame.tobytes())
        if (f - f0) % 48 == 0:
            print(f"  {name} {f-f0}/{f1-f0} {time.time()-t_start:.0f}s", flush=True)
    proc.stdin.close(); proc.wait()
    print("done", out, round(time.time() - t_start), "s", flush=True)


if __name__ == "__main__":
    render(float(sys.argv[1]), float(sys.argv[2]), sys.argv[3])
