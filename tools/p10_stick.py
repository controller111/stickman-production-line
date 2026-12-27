#!/usr/bin/env python3
"""15 s test: phase-10 master body UNDRESSED (stick-man), his spiky head side/front,
walking on his own street art, voice muxed in."""
import sys, json, math, subprocess, time
sys.path.insert(0, "/workspace/film")
sys.path.insert(0, "/downloads/film/engine")
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import art, film as F
import dress_fig as DF
import importlib
_p10dress = importlib.import_module('p10engine.dress')
import p10_film as P10

FW, FH = F.FW, F.FH
FPS = 24
F.SCRIM = F.scrim()
STREET = "/downloads/1000275543-ed688263-94014ca6.jpg"


def keyed(path, w, h):
    im = Image.open(path).convert("RGB")
    a = np.array(im).astype(np.uint8)
    mx = a.max(axis=2)
    alpha = np.clip((mx.astype(np.int16) - 10) * 12, 0, 255).astype(np.uint8)
    rgba = np.dstack([a, alpha])
    out = Image.fromarray(rgba, "RGBA")
    return out.resize((w, h), Image.LANCZOS)


def sky(w, h):
    top = np.array([46, 34, 56]); mid = np.array([196, 108, 66]); bot = np.array([242, 196, 128])
    rows = []
    for y in range(h):
        u = y / (h - 1)
        c = top + (mid - top) * min(1.0, u / 0.55) if u < 0.55 else mid + (bot - mid) * ((u - 0.55) / 0.45)
        rows.append(c)
    arr = np.repeat(np.array(rows, dtype=np.uint8)[:, None, :], w, axis=1)
    return Image.fromarray(arr, "RGB")


_PATCHED = [False]


def no_outlines():
    """draw the body as filled pieces with no internal garment seams"""
    if _PATCHED[0]:
        return
    C = _p10dress.Canvas
    _poly = C.poly
    _line = C.line
    C.poly = lambda self, pts, fill, ol=0: _poly(self, pts, fill, 0)
    C.tube = lambda self, pts, w, col, ol=0: _line(self, pts, col, w)
    _u = _p10dress.union
    _p10dress.union = lambda c, shapes, fill, ol=0: _u(c, shapes, fill, 0)
    _p10dress.W_NECK = 0.082
    _PATCHED[0] = True


def silhouette(arr_shape, pose, outfit, origin, hpx):
    """mask of the body alone (head left out) so one outline can be stroked round it"""
    import cv2
    g = np.zeros((arr_shape[0], arr_shape[1], 3), np.uint8)
    g[:] = (0, 255, 0)
    import importlib as _il
    headlib = _il.import_module('p10engine.head')
    old = headlib.compose
    headlib.compose = lambda view, **kw: (np.zeros((4, 4, 4), np.float32), {'neck': (2.0, 4.0), 'pixels_per_H': 100.0})
    try:
        _p10dress.character(g, pose, outfit, origin, hpx, "closed")
    finally:
        headlib.compose = old
    m = ((g[:, :, 1] < 250) | (g[:, :, 0] > 12) | (g[:, :, 2] > 12)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return m


def head_at(png, head_h_world, pivot_k):
    """like dress_fig.head_override, with the pivot height under our control"""
    import importlib as _il
    headlib = _il.import_module('p10engine.head')
    im = Image.open(png).convert("RGBA")
    a0 = np.array(im)
    ys, xs = np.nonzero(a0[..., 3] > 8)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    arr = a0[y0:y1, x0:x1].astype(np.float32)
    arr[..., :3] *= arr[..., 3:4] / 255.0
    ppH = arr.shape[0] * DF.WORLD_H / head_h_world
    pivot = (arr.shape[1] * 0.5, arr.shape[0] * pivot_k)
    old = headlib.compose
    headlib.compose = lambda view, **kw: (arr, {"neck": pivot, "pixels_per_H": ppH})
    return lambda: setattr(headlib, "compose", old)


def bare_outfit(skin):
    hexc = "#%02x%02x%02x" % skin
    return {"top": hexc, "shorts": hexc, "shoes": ["bare"], "sleeve": 1.0}


def main(t_end=15.0, out_name="stick_test"):
    T = json.load(open("/workspace/film/timing1n.json"))
    caps = T["captions"]
    t0 = time.time()

    bg = sky(FW, FH)
    raw = Image.open(STREET).convert("RGB")
    ra = np.array(raw)
    rows = np.nonzero(ra.max(axis=2).max(axis=1) > 14)[0]
    base = int(rows.max()) + 1
    sc = FH / base
    st = keyed(STREET, int(raw.size[0] * sc), int(raw.size[1] * sc))
    left = max(0, (st.size[0] - FW) // 2)
    st = st.crop((left, 0, left + FW, FH))
    bg.paste(st, (0, 0), st)

    SIDE = "/downloads/characters/casts/square/spiky/head/side.png"
    FRONT = "/downloads/characters/casts/square/spiky/expressions/09_worried.png"

    class Stick:
        def __init__(self):
            self.skin = P10.face_colour(FRONT)
            self.outfit = bare_outfit(self.skin)
            self.head_h = DF.WORLD_H / 6.0
            self.side = DF.Actor(SIDE, self.head_h, self.outfit, "walk_side")
            self.front_png = FRONT

        def draw(self, arr, origin, hpx, walking, phase):
            import cv2
            P10.set_skin(self.skin)
            no_outlines()
            if walking:
                pose = _p10dress.pose_at(DF.mot("walk_side"), "side", phase)
            else:
                pose = _p10dress.pose_at(DF.mot("talk"), "front", phase)
            m = silhouette(arr.shape, pose, self.outfit, origin, hpx)
            undo = head_at(SIDE if walking else self.front_png, self.head_h,
                           1.02 if walking else 1.13)
            try:
                _p10dress.character(arr, pose, self.outfit, origin, hpx, "closed")
            finally:
                undo()
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(arr, cnts, -1, (26, 21, 18), 5, cv2.LINE_AA)

    stk = Stick()
    out = f"/workspace/film/out/{out_name}.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    ci = 0
    f1 = int(round(t_end * FPS))
    for f in range(f1):
        t = f / FPS
        frame = bg.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        walking = t < 7.6
        x = 430 + (30 * t if walking else 30 * 7.6)
        h = 880
        y = 1772
        sh = Image.new("RGBA", (int(h * 0.34), int(h * 0.055)), (0, 0, 0, 0))
        ImageDraw.Draw(sh).ellipse([0, 0, sh.size[0] - 1, sh.size[1] - 1], fill=(58, 38, 22, 130))
        sh = sh.filter(ImageFilter.GaussianBlur(4))
        frame.paste(sh, (int(x - sh.size[0] / 2), int(y - sh.size[1] * 0.55)), sh)
        arr = np.array(frame, dtype=np.uint8)
        ph = (t * 1.9) % 1.0 if walking else 0.60
        stk.draw(arr, (int(x), int(y)), h, walking, ph)
        frame = Image.fromarray(arr)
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
         sys.argv[2] if len(sys.argv) > 2 else "stick_test")
