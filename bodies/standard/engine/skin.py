"""Skin mode: each arm and leg is ONE continuous outlined shape over its joints (no rigid pieces, no joint rings).
Thickness is read from the approved pieces, so the character keeps its proportions; joints come from the same poses."""
import numpy as np, cv2

SKIN, SHADE, INK = (193, 187, 188), (165, 160, 162), (20, 16, 18)     # the approved body greys
HAND, HAND_SH = (255, 152, 32), (226, 122, 16)
OUTLINE, MIN_END = 0.0036, 0.049                                     # fractions of H (ends cover the ring in the shoe sprite)

def widths(img, pivot, length_px, hp=1200):
    """thickness (fraction of H) along a piece, sampled between its two joints"""
    out = []
    for t in np.linspace(0.15, 0.85, 8):
        xs = np.nonzero(img[int(pivot[1]+t*length_px), :, 3] > 127)[0]
        out.append((xs.max()-xs.min()+1)/hp)
    return np.array(out)

def _path(a, b, c, wa, wb):
    """root -> joint -> end with a rounded bend, and the width at every point"""
    soft = 0.30; p, q = b+(a-b)*soft, b+(c-b)*soft; u = np.linspace(0, 1, 14)[1:-1, None]
    first = a+(p-a)*np.linspace(0, 1, 12)[:, None]; bend = (1-u)**2*p+2*u*(1-u)*b+u*u*q; last = q+(c-q)*np.linspace(0, 1, 12)[:, None]
    pts = np.vstack([first, bend, last])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    l1 = np.linalg.norm(b-a); l2 = np.linalg.norm(c-b); split = d[-1]*l1/(l1+l2)
    src = np.r_[np.linspace(0, split, len(wa)), np.linspace(split, d[-1], len(wb)+1)[1:]]
    w = np.interp(d, src, np.r_[wa, wb]); w[0] = max(w[0], MIN_END); w[-1] = max(w[-1], MIN_END)
    return pts, w

def _layer(shape, polys, discs, fill, ol_px, shade=None):
    """union of shapes -> premultiplied float RGBA with one outline around it"""
    m = np.zeros(shape, np.uint8)
    for p in polys: cv2.fillPoly(m, [np.round(p*16).astype(np.int32)], 255, cv2.LINE_8, 4)
    for c, r in discs: cv2.circle(m, tuple(np.round(c*16).astype(int)), int(round(r*16)), 255, -1, cv2.LINE_8, 4)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(shape+(4,), np.uint8)
    cv2.drawContours(out, cnt, -1, fill+(255,), -1, cv2.LINE_AA)
    if shade is not None:
        sh = np.zeros(shape, np.uint8); cv2.fillPoly(sh, [np.round(shade*16).astype(np.int32)], 255, cv2.LINE_8, 4)
        out[(sh > 0) & (m > 0)] = SHADE+(255,)
    cv2.drawContours(out, cnt, -1, INK+(255,), ol_px, cv2.LINE_AA)
    out = out.astype(np.float32); out[..., :3] *= out[..., 3:4]/255.0
    return out

def over(dst, src): dst[:] = src+dst*(1-src[..., 3:4]/255.0)

def limb(canvas, a, b, c, wa, wb, hpx):
    pts, w = _path(np.asarray(a, float), np.asarray(b, float), np.asarray(c, float), wa, wb)
    d = np.gradient(pts, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]+1e-9
    n = np.stack([-d[:, 1], d[:, 0]], 1); n[n[:, 0] < 0] *= -1; r = (w*hpx/2)[:, None]
    body = np.vstack([pts+n*r, (pts-n*r)[::-1]])
    shade = np.vstack([pts+n*r, (pts+n*r*0.45)[::-1]])
    over(canvas, _layer(canvas.shape[:2], [body], [(pts[0], r[0, 0]), (pts[-1], r[-1, 0])], SKIN, max(1, int(round(OUTLINE*hpx))), shade))

_HAND = np.array([(-.016, -.004), (.016, -.004), (.024, .014), (.040, .030), (.034, .046), (.021, .038), (.024, .066), (.012, .078), (.004, .060),
                  (-.001, .082), (-.014, .078), (-.015, .060), (-.025, .064), (-.031, .040), (-.024, .014)])

def hand(canvas, wrist, elbow, mirror, hpx):
    v = np.asarray(wrist, float)-np.asarray(elbow, float); v /= np.linalg.norm(v)+1e-9; side = np.array([v[1], -v[0]])
    p = _HAND.copy()
    for _ in range(2): p = np.stack([.75*p+.25*np.roll(p, -1, 0), .25*p+.75*np.roll(p, -1, 0)], 1).reshape(-1, 2)
    pts = np.asarray(wrist, float)+(p[:, :1]*mirror*side+p[:, 1:]*v)*hpx
    over(canvas, _layer(canvas.shape[:2], [pts], [], HAND, max(1, int(round(OUTLINE*hpx)))))
