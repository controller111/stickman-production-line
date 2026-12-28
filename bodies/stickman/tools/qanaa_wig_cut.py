#!/usr/bin/env python3
"""The long wig cut out of Mohamed's own turnaround sheet, not drawn in code.

    in   films/qanaa/assets/girl_turnaround_ponytail.jpg  his three views, full body (tied-back wig)
    out  films/qanaa/assets/wig_cut/{front,side,back}.png  his hair pixels, his outline, alpha cut
         films/qanaa/assets/wig_cut/measure.json           what was measured, in his pixels

The brown is segmented on colour, the largest blob per view is kept, small holes (his own ink
strand lines) are closed, and the ink outline touching the hair is kept so the cut edge is his
line and not ours. Nothing is redrawn.
"""
import os, json
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, 'films', 'qanaa', 'assets')
SHEET = os.path.join(ASSETS, 'girl_turnaround_ponytail.jpg')
OUT = os.path.join(ASSETS, 'wig_cut')
VIEWS = ('front', 'side', 'back')


def masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    hair = ((V >= 30) & (V <= 150) & (S >= 110) & (H >= 5) & (H <= 25)).astype(np.uint8)
    ink = (V <= 90).astype(np.uint8)
    skin = ((S >= 140) & (V >= 170) & (H >= 8) & (H <= 32)).astype(np.uint8)
    return hair, ink, skin


def _fill_small_holes(m, frac=0.03):
    inv = (1 - m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 8)
    total = float(m.sum())
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if x <= 1 or y <= 1 or x + w >= m.shape[1] - 1 or y + h >= m.shape[0] - 1:
            continue            # background / the face opening reaches an edge
        if a < frac * total:
            m[lab == i] = 1
    return m


def cut(img, hair, ink, skin, region):
    x0, y0, x1, y1 = region
    m = np.zeros(hair.shape, np.uint8)
    m[y0:y1, x0:x1] = hair[y0:y1, x0:x1]
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        raise SystemExit('no hair found in ' + str(region))
    keep = 1 + int(np.argmax(st[1:, 4]))
    m = (lab == keep).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = _fill_small_holes(m)
    # her ear tabs are skin inside the wig: take them out, the cut is hair only
    sk = cv2.dilate(skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = (m & (1 - sk)).astype(np.uint8)
    m = _fill_small_holes(m, 0.02)
    # his own ink line, only where it touches the hair
    ring = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    edge = (ring & ink).astype(np.uint8)
    out = np.maximum(m, edge)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    out = _fill_small_holes(out, 0.05)
    n2, l2, s2, _ = cv2.connectedComponentsWithStats(out, 8)
    area = float(out.sum())
    keep = np.zeros_like(out)
    for i in range(1, n2):
        if s2[i, 4] >= 0.02 * area:
            keep[l2 == i] = 1
    return keep


def main():
    os.makedirs(OUT, exist_ok=True)
    img = cv2.imread(SHEET)[..., ::-1].copy()
    hair, ink, skin = masks(img)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hair, 8)
    blobs = sorted([i for i in range(1, n) if st[i, 4] > 3000], key=lambda i: st[i, 0])
    if len(blobs) != 3:
        raise SystemExit('expected three views, found %d' % len(blobs))
    meas = {}
    for view, i in zip(VIEWS, blobs):
        x, y, w, h, a = st[i]
        region = (max(0, x - 12), max(0, y - 12), min(img.shape[1], x + w + 12), min(img.shape[0], y + h + 12))
        m = cut(img, hair, ink, skin, region)
        ys, xs = np.where(m > 0)
        bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        rgba = np.zeros((img.shape[0], img.shape[1], 4), np.uint8)
        rgba[..., :3] = img
        rgba[..., 3] = (m * 255).astype(np.uint8)
        crop = rgba[by0:by1 + 1, bx0:bx1 + 1]
        cv2.imwrite(os.path.join(OUT, view + '.png'), cv2.cvtColor(crop, cv2.COLOR_RGBA2BGRA))
        d = {'bbox': [bx0, by0, bx1, by1], 'w': int(bx1 - bx0 + 1), 'h': int(by1 - by0 + 1)}
        if view != 'back':
            # her face = the skin blob with the widest single-row run, so the ear tabs do not count
            sb = np.zeros(skin.shape, np.uint8)
            sb[region[1]:region[3], region[0]:region[2]] = skin[region[1]:region[3], region[0]:region[2]]
            ns, ls, ss, _ = cv2.connectedComponentsWithStats(sb, 8)
            best, pick = 0, 0
            for j in range(1, ns):
                if ss[j, 4] < 500:
                    continue
                bx, by, bw, bh, _a = ss[j]
                run = 0
                for yy in range(by, by + bh):
                    cur = 0
                    for v in sb[yy, bx:bx + bw]:
                        cur = cur + 1 if v else 0
                        run = max(run, cur)
                if run > best:
                    best, pick = run, j
            fx, fy, fw, fh, _a = ss[pick]
            d['face'] = [int(fx), int(fy), int(fx + fw - 1), int(fy + fh - 1)]
            d['face_w'] = int(best)
            d['face_h'] = int(fh)
            d['hair_vs_face_w'] = round(d['w'] / float(best), 3)
            d['hair_below_chin'] = int(d['bbox'][3] - (fy + fh - 1))
            d['hair_below_chin_in_face_h'] = round(d['hair_below_chin'] / float(fh), 3)
            d['hair_above_face_top'] = int(fy - d['bbox'][1])
            # her eye: the biggest near-black blob wholly inside the face box, so the wig can be
            # anchored on the same anchor the eyes and mouth layers use
            em = np.zeros(skin.shape, np.uint8)
            em[(img[..., :3].max(axis=2) <= 100)] = 1
            em[:fy, :] = 0; em[fy + fh:, :] = 0; em[:, :fx] = 0; em[:, fx + fw:] = 0
            ne, le, se, ce = cv2.connectedComponentsWithStats(em, 8)
            cand = [j for j in range(1, ne) if 120 <= se[j, 4] <= 6000]
            if cand:
                cand = sorted(cand, key=lambda j: se[j, 4], reverse=True)[:2]
                d['eye'] = [round(float(np.mean([ce[j][0] for j in cand])), 1),
                            round(float(np.mean([ce[j][1] for j in cand])), 1)]
        meas[view] = d
        print(view, d)
    json.dump(meas, open(os.path.join(OUT, 'measure.json'), 'w'), indent=1)
    print('cut written to', OUT)


if __name__ == '__main__':
    main()
