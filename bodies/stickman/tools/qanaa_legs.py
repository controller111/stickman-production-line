#!/usr/bin/env python3
"""Seated legs drawn as our own layer, over the engine's legs.

The rig's side view builds a leg from two thin tubes, so a seated cross-legged figure has no wide low
mass and reads as a crouch. This draws the seated legs as fat tubes along the same joints - the engine's
pose still decides where the hip, knee and ankle are - then lays that over the engine's own legs, so the
silhouette is a wide low seated mass instead of two thin sticks. The hands are lifted out first and put
back on top, so they stay visible in her lap.
"""
import numpy as np, cv2

OUTLINE = (27, 27, 27)
FAR_SHADE = 0.86
R_NEAR = 0.086          # H, half-thickness of the near thigh
R_FAR = 0.074
R_SHIN = 0.070


def _rgb(c):
    if isinstance(c, str) and c.startswith('#'):
        return (int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16))
    return tuple(c)


def _pt(P, origin, hpx):
    return (int(round(origin[0] + float(P[0]) * hpx)), int(round(origin[1] - float(P[1]) * hpx)))


def _tube(mask, pts, r, val=255):
    """a fat capsule along the joints, drawn as quads + round caps (cv2.line caps out at 255 px)"""
    r = int(round(r))
    for a, b in zip(pts[:-1], pts[1:]):
        ax, ay = a; bx, by = b
        L = max(1.0, ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5)
        nx, ny = -(by - ay) / L * r, (bx - ax) / L * r
        quad = np.array([[ax + nx, ay + ny], [bx + nx, by + ny], [bx - nx, by - ny], [ax - nx, ay - ny]], np.int32)
        cv2.fillPoly(mask, [quad], val, cv2.LINE_AA)
    for p in pts:
        cv2.circle(mask, p, r, val, -1, cv2.LINE_AA)


def seated(img, al, O, hpx, origin, outfit, floor_pad=0.02):
    """img RGB uint8, al uint8 alpha, O pose dict -> sprite with the seated leg mass on it."""
    pants = _rgb(outfit.get('pants') or outfit.get('top'))
    stars = _rgb(outfit['stars']) if outfit.get('stars') else None
    skin = _rgb(outfit.get('skin', (240, 145, 43)))
    h, w = al.shape

    ox, oy = float(O['pelvis'][0]), float(O['pelvis'][1])
    arm = np.zeros((h, w), np.uint8)
    for t in 'ab':
        _tube(arm, [_pt(O['elbow_' + t], origin, hpx), _pt(O['wrist_' + t], origin, hpx)], 0.050 * hpx)
        _tube(arm, [_pt(O['shoulder_' + t], origin, hpx), _pt(O['elbow_' + t], origin, hpx)], 0.044 * hpx)
    keep = []
    ys, xs = np.nonzero(arm)
    if len(xs):
        x0, x1 = max(0, xs.min() - 4), min(w, xs.max() + 5)
        y0, y1 = max(0, ys.min() - 4), min(h, ys.max() + 5)
        keep.append((x0, x1, y0, y1, img[y0:y1, x0:x1].copy(), al[y0:y1, x0:x1].copy(),
                     arm[y0:y1, x0:x1].copy()))

    # the seated legs, drawn as fat limbs one over the other so the fold reads: far thigh, far shin,
    # then the near thigh and the near shin crossing in front of them. H units, pelvis at (0,0), +x forward.
    ox, oy = float(O['pelvis'][0]), float(O['pelvis'][1])
    def _c(pt):
        return (int(round(origin[0] + (pt[0] + ox) * hpx)), int(round(origin[1] - (pt[1] + oy) * hpx)))
    def _limb(mask, pts, r0, r1):
        A, B = np.array(pts[0], float), np.array(pts[1], float)
        L = max(1.0, np.linalg.norm(B - A)); u = (B - A) / L; n = np.array([-u[1], u[0]])
        cv2.fillPoly(mask, [np.array([A + n * r0 * hpx, B + n * r1 * hpx, B - n * r1 * hpx, A - n * r0 * hpx], np.int32)], 255)
        cv2.circle(mask, tuple(np.int32(A)), int(r0 * hpx), 255, -1, cv2.LINE_AA)
        cv2.circle(mask, tuple(np.int32(B)), int(r1 * hpx), 255, -1, cv2.LINE_AA)
    # (far leg first, then the near leg in front of it)
    LIMBS = [('_f', [(-0.005, 0.040), (0.100, 0.062)], 0.045, 0.058, FAR_SHADE),
             ('_f', [(0.100, 0.062), (0.030, 0.014)], 0.052, 0.040, FAR_SHADE),
             ('_n', [(0.000, 0.062), (0.132, 0.086)], 0.050, 0.072, 1.0),
             ('_n', [(0.132, 0.086), (0.048, 0.016)], 0.062, 0.046, 1.0)]
    lay = np.zeros((h, w, 3), np.uint8)
    m_all = np.zeros((h, w), np.uint8)
    lw = max(3, int(0.009 * hpx))
    for tag, pts, r0, r1, shade in LIMBS:
        m = np.zeros((h, w), np.uint8)
        _limb(m, [_c(q) for q in pts], r0, r1)
        m = cv2.GaussianBlur(m, (0, 0), 0.008 * hpx)
        m = (m > 127).astype(np.uint8) * 255
        edge = cv2.dilate(m, np.ones((lw * 2 + 1,) * 2, np.uint8))
        lay[edge > 0] = OUTLINE
        col = tuple(int(v * shade) for v in pants)
        lay[m > 0] = col
        if stars and tag == '_n':
            for sx, sy in ((0.020, 0.060), (0.080, 0.085), (0.115, 0.045), (0.060, 0.020)):
                cxy = _c((sx, sy)); rr = 0.015 * hpx
                ang = np.linspace(-np.pi / 2, 1.5 * np.pi, 11)
                rad = np.where(np.arange(11) % 2 == 0, rr, rr * 0.42)
                cv2.fillPoly(lay, [np.array([(cxy[0] + q * np.cos(t), cxy[1] + q * np.sin(t))
                                             for q, t in zip(rad, ang)], np.int32)], stars, cv2.LINE_AA)
        m_all = np.maximum(m_all, m)
    # bare feet peeking out at the front of the mass
    for fx, fy in ((0.108, 0.008), (0.052, -0.012)):
        cxy = _c((fx, fy)); ax_ = (int(0.036 * hpx), int(0.020 * hpx))
        cv2.ellipse(lay, cxy, ax_, 0, 0, 360, skin, -1, cv2.LINE_AA)
        cv2.ellipse(lay, cxy, ax_, 0, 0, 360, OUTLINE, max(1, int(0.005 * hpx)), cv2.LINE_AA)
        m_all = np.maximum(m_all, np.zeros((h, w), np.uint8))
    a = (m_all.astype(np.float32) / 255.0)[..., None]
    img = (lay.astype(np.float32) * a + img.astype(np.float32) * (1 - a)).astype(np.uint8)
    al = np.maximum(al, m_all)
    for x0, x1, y0, y1, sub, suba, mk in keep:
        s = ((suba.astype(np.float32) / 255.0) * (mk > 0))[..., None]
        img[y0:y1, x0:x1] = (sub.astype(np.float32) * s + img[y0:y1, x0:x1].astype(np.float32) * (1 - s)).astype(np.uint8)
        al[y0:y1, x0:x1] = np.maximum(al[y0:y1, x0:x1], (suba * (mk > 0)).astype(np.uint8))
    return img, al
