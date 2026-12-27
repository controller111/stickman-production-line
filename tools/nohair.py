"""his head with the hair removed: his face, his features, the head closed in his ink."""
import numpy as np, cv2
from PIL import Image, ImageDraw

SRC = "/downloads/characters/casts/square/spiky/head/{}.png"
FRONT = "/downloads/characters/casts/square/spiky/expressions/00_neutral.png"
SKIN = (247, 166, 22)
INK = (24, 20, 16, 255)


def build(view):
    src = FRONT if view == "front" else SRC.format(view)
    a = np.asarray(Image.open(src).convert("RGBA")).astype(np.int16)
    al = a[..., 3] > 8
    face = (al & (a[..., 0] > 170) & (a[..., 1] > 80) & (a[..., 1] < 215) & (a[..., 2] < 95)).astype(np.uint8)
    face = cv2.morphologyEx(face, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    face = cv2.morphologyEx(face, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(face)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, 4])); face = (lab == i).astype(np.uint8)
    ff = face.copy(); mm = np.zeros((face.shape[0] + 2, face.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mm, (0, 0), 1)
    face = (face.astype(bool) | (ff == 0)).astype(np.uint8)
    fy, fx = np.nonzero(face)
    ay, ax = np.nonzero(al)
    x0, x1 = ax.min(), ax.max()                 # the whole head is the box: his silhouette width
    y1 = fy.max()                               # chin at the bottom of the box
    w = x1 - x0 + 1
    h = int(w * 0.98)
    left = x0
    top = max(0, y1 - h + 1)
    box = (max(0, left), top, min(a.shape[1], left + w), min(a.shape[0], y1 + 1))
    W, H = box[2] - box[0], box[3] - box[1]
    out = np.zeros((H, W, 4), np.uint8); out[..., :3] = SKIN; out[..., 3] = 255
    crop = a[box[1]:box[3], box[0]:box[2]]
    blob = (face[box[1]:box[3], box[0]:box[2]] > 0).astype(np.uint8)
    inner = cv2.erode(blob, np.ones((31, 31), np.uint8)) > 0
    dark = crop[..., :3].max(axis=2) < 110
    keep = inner & dark                       # his own features only, no hairline
    out[keep] = crop[keep]
    im = Image.fromarray(out, "RGBA")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([3, 3, W - 4, H - 4], radius=int(W * 0.15), outline=INK, width=max(6, int(W * 0.012)))
    return im


for v in ("front", "side", "back"):
    im = build(v); im.save(f"/workspace/film/heads/nohair_{v}.png"); print(v, im.size)
