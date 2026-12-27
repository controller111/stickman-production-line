#!/usr/bin/env python3
"""15 s test on HIS body: master_body side rig (thick ink, joint rings) + his spiky side head,
walking on his own street art. No outfits, no invented floor."""
import sys, json, math, subprocess, time
sys.path.insert(0, "/workspace/film")
sys.path.insert(0, "/downloads/film/engine")
sys.path.insert(0, "/downloads/phase10/master_body")
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import film as F
from masterbody import spec as specmod, kit, walk, rig, heads

FW, FH = F.FW, F.FH
FPS = 24
F.SCRIM = F.scrim()
STREET = "/downloads/1000275543-ed688263-94014ca6.jpg"
SPEC = "/downloads/phase10/characters/master-body/spec.md"


def keyed(path, w, h):
    im = Image.open(path).convert("RGB")
    a = np.array(im).astype(np.uint8)
    alpha = np.clip((a.max(axis=2).astype(np.int16) - 10) * 12, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([a, alpha]), "RGBA").resize((w, h), Image.LANCZOS)


def sky(w, h):
    top = np.array([46, 34, 56]); mid = np.array([196, 108, 66]); bot = np.array([242, 196, 128])
    rows = []
    for y in range(h):
        u = y / (h - 1)
        c = top + (mid - top) * min(1.0, u / 0.55) if u < 0.55 else mid + (bot - mid) * ((u - 0.55) / 0.45)
        rows.append(c)
    return Image.fromarray(np.repeat(np.array(rows, np.uint8)[:, None, :], w, axis=1), "RGB")


def head_with_anchor(png, out_png):
    """copy the head and write the neck anchor the engine expects, measured from its own ink"""
    im = Image.open(png).convert("RGBA")
    a = np.array(im)
    ys, xs = np.nonzero(a[..., 3] > 8)
    wb = float(xs.max() - xs.min() + 1)
    hb = float(ys.max() - ys.min() + 1)
    # his pose card: head width 216 px against body height 960 px -> 0.225 H, measured on the ink
    sc = (0.225 * walk.HP) / wb
    im = im.resize((max(1, int(im.size[0] * sc)), max(1, int(im.size[1] * sc))), Image.LANCZOS)
    nx = (xs.min() + 0.38 * (xs.max() - xs.min())) * sc
    ny = (ys.max() - 0.005 * hb) * sc
    im.save(out_png)
    json.dump({"neck": [float(nx), float(ny)]}, open(out_png.replace(".png", ".json"), "w"))
    return out_png


def main(t_end=15.0, out_name="body_test"):
    T = json.load(open("/workspace/film/timing1n.json"))
    caps = T["captions"]
    t0 = time.time()

    raw = Image.open(STREET).convert("RGB")
    ra = np.array(raw)
    base = int(np.nonzero(ra.max(axis=2).max(axis=1) > 14)[0].max()) + 1
    sc = 1.12
    st = keyed(STREET, int(raw.size[0] * sc), int(raw.size[1] * sc))
    left = max(0, (st.size[0] - FW) // 2)
    top = max(0, int(base * sc) - FH)
    bg = sky(FW, FH)
    cut = st.crop((left, top, left + FW, top + FH))
    bg.paste(cut, (0, 0), cut)

    S = specmod.load(SPEC)
    K = kit.build(S, walk.HP)
    side_head = head_with_anchor("/downloads/characters/casts/square/spiky/head/side.png",
                                 "/workspace/film/heads/spiky_side.png")
    body = walk.Body(S, K, side_head)
    from front_body import FrontBody
    front = FrontBody("/workspace/film/heads/spiky_front.png")

    k = 780.0 / walk.WORLD_H
    base_y = 1620.0
    out = f"/workspace/film/out/{out_name}.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    ci = 0
    N = int(round(t_end * FPS))
    for f in range(N):
        t = f / FPS
        walking = t < 7.6
        A = 1.0 if walking else 0.0
        p = (t * 1.85) % 1.0
        pose = walk.leg_pose(p, A)
        pose.update(walk.arm_walk(p, A))
        low, _ = body.lowest(pose)
        x = (34 * t) if walking else (34 * 7.6)
        Tt = rig.world_transforms(body.list, body.pose_with_rest(pose), (x, -low))
        frame = bg.copy()
        cx = 360.0
        sh = Image.new("RGBA", (int(780 * 0.34), int(780 * 0.055)), (0, 0, 0, 0))
        ImageDraw.Draw(sh).ellipse([0, 0, sh.size[0] - 1, sh.size[1] - 1], fill=(58, 38, 22, 130))
        sh = sh.filter(ImageFilter.GaussianBlur(4))
        frame.paste(sh, (int(cx + x * k - sh.size[0] / 2), int(base_y - sh.size[1] * 0.55)), sh)
        canvas = np.zeros((FH, FW, 4), np.float32)
        if walking:
            for piece in body.list:
                R, piv, _ = Tt[piece.name]
                rig.draw(canvas, piece, R, (cx + piv[0] * k, base_y + piv[1] * k), k)
        else:
            front.draw(canvas, (cx + x * k, base_y), k)
        arr = np.asarray(frame, np.float32)
        a = canvas[..., 3:4] / 255.0
        arr = canvas[..., :3] * a + arr * (1 - a)
        frame = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        while ci < len(caps) and t >= caps[ci]["end"]:
            ci += 1
        if ci < len(caps) and caps[ci]["start"] <= t < caps[ci]["end"]:
            frame.paste(F.SCRIM, (0, FH - 520), F.SCRIM)
            img = F.caption_image(caps[ci]["text"])
            frame.paste(img, (0, 0), img)
        proc.stdin.write(frame.tobytes())
        if f % 96 == 0:
            print(" ", f, f"{time.time()-t0:.0f}s", flush=True)
    proc.stdin.close(); proc.wait()
    av = out.replace(".mp4", "_av.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out, "-i", "/downloads/f1_b07-16dc4f72.m4a",
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-t", str(t_end), "-movflags", "+faststart", av], check=True)
    print("done", av, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 15.0,
         sys.argv[2] if len(sys.argv) > 2 else "body_test")
