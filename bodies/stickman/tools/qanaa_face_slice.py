#!/usr/bin/env python3
"""Slice his face sheet into cells and layers, from the SVG itself.

The sheet is 12 paths in three groups. Each path is one colour (black, white, blue tears, pink
hearts, brown), and each path holds many subpaths scattered across the grid: one subpath is one
piece of ink in one cell. So a piece is addressable in the vector source even where two pieces touch
on the page, which a raster component pass cannot do.

Plan: split every path into its subpaths, put each subpath in the cell it falls in, then split a
cell's pieces into brow / eyes / mouth by height - the pieces of all four cells in a row share the
face layout, so they cluster into three bands. Each part is written back out as its own SVG with the
sheet's own viewBox and rendered from the vector at full resolution, then cropped to its ink.

Layout: rows 1-3 and 7-8 are front faces, rows 4-6 and 9 are side faces. 20 front, 16 side.
"""
import json, os, re, shutil, subprocess
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# his face sheet, committed in the repo; the /downloads copy was where it first arrived
SVG = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'source', 'face_sheet_features.svg')
if not os.path.exists(SVG):
    SVG = '/downloads/girl_x5f_features_x5f_only_x5f_all-2fd2edf8.svg'
OUT = os.path.join(ROOT, 'films', 'qanaa', 'assets', 'face_sheet', 'slices')
WORK = os.path.join(ROOT, 'out', 'qanaa', '_face_slice_work')
MAGICK = shutil.which('magick') or '/opt/instinct/media/bin/magick'
W, H = 2048, 3456
PAD = 6
BANDS = ['brow', 'eyes', 'mouth']
FRONT_ROWS = {1, 2, 3, 7, 8}
NUM = re.compile(r'-?\d+\.?\d*')


def parse_svg():
    s = open(SVG).read()
    pieces = []
    for gid, body in re.findall(r'<g id="([^"]+)">(.*?)</g>', s, re.S):
        for attrs in re.findall(r'<path\b([^>]*?)/>', body, re.S):
            d = re.search(r'd="([^"]*)"', attrs).group(1)
            fill = re.search(r'fill="([^"]*)"', attrs).group(1)
            for sp in [x for x in re.split(r'(?=M )', d) if x.strip()]:
                v = [float(x) for x in NUM.findall(sp)]
                xs, ys = v[0::2], v[1::2]
                pieces.append({'group': gid, 'fill': fill, 'd': sp.strip(),
                               'bb': [min(xs), min(ys), max(xs), max(ys)]})
    return pieces


def runs(mask_1d, gap=1):
    out, inb, s = [], False, 0
    for i, v in enumerate(mask_1d):
        if v > 0 and not inb:
            s = i; inb = True
        elif v == 0 and inb:
            out.append([s, i - 1]); inb = False
    if inb:
        out.append([s, len(mask_1d) - 1])
    if not out:
        return []
    merged = [out[0]]
    for r in out[1:]:
        if r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [tuple(m) for m in merged]


def kmeans1d(vals, k, iters=60):
    vals = np.asarray(vals, float)
    cs = np.percentile(vals, np.linspace(10, 90, k))
    lab = None
    for _ in range(iters):
        d = np.abs(vals[:, None] - cs[None, :])
        newlab = d.argmin(1)
        new = np.array([vals[newlab == i].mean() if (newlab == i).any() else cs[i] for i in range(k)])
        if lab is not None and np.array_equal(newlab, lab):
            break
        lab, cs = newlab, new
    order = np.argsort(cs)
    remap = {int(o): i for i, o in enumerate(order)}
    return np.array([remap[int(l)] for l in lab]), cs[order]


def render(subs_by_fill, tag):
    """Render a set of subpaths (grouped by fill) as its own SVG, full sheet, then crop to ink."""
    body = ''.join('<path d="%s" fill="%s" fill-rule="evenodd"/>' % (' '.join(ds), fill)
                   for fill, ds in subs_by_fill.items())
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">%s</svg>'
           % (W, H, W, H, body))
    sp = os.path.join(WORK, tag + '.svg')
    pp = os.path.join(WORK, tag + '.png')
    open(sp, 'w').write(svg)
    subprocess.run([MAGICK, '-background', 'none', '-density', '96', sp, 'png32:' + pp], check=True)
    a = np.array(Image.open(pp).convert('RGBA'))
    ink = a[..., 3] > 0
    ys, xs = np.where(ink)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    crop = a[box[1]:box[3], box[0]:box[2]].copy()
    os.remove(pp); os.remove(sp)
    return crop, box


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)
    pieces = parse_svg()
    print('pieces', len(pieces))

    # grid from the piece extents themselves
    rowmask = np.zeros(H, bool); colmask = np.zeros(W, bool)
    for p in pieces:
        rowmask[int(p['bb'][1]):int(p['bb'][3]) + 1] = True
        colmask[int(p['bb'][0]):int(p['bb'][2]) + 1] = True
    rows = runs(rowmask.astype(int), gap=60)
    cols = runs(colmask.astype(int), gap=60)
    print('rows', rows)
    print('cols', cols)

    def cell_of(p):
        cy = (p['bb'][1] + p['bb'][3]) / 2
        cx = (p['bb'][0] + p['bb'][2]) / 2
        ri = next((i for i, (a, b) in enumerate(rows) if a - 2 <= cy <= b + 2), None)
        ci = next((i for i, (a, b) in enumerate(cols) if a - 2 <= cx <= b + 2), None)
        return ri, ci

    cells = {}
    for p in pieces:
        ri, ci = cell_of(p)
        if ri is None or ci is None:
            print('  unplaced piece', p['fill'], p['bb']); continue
        cells.setdefault((ri, ci), []).append(p)

    index = {'source': os.path.basename(SVG), 'size': [W, H],
             'layout': 'rows 1-3 and 7-8 front faces, rows 4-6 and 9 side faces',
             'cells': []}

    for ri in range(len(rows)):
        for ci in range(len(cols)):
            ps = cells.get((ri, ci))
            if not ps:
                continue
            view = 'front' if ri + 1 in FRONT_ROWS else 'side'
            cid = '%s_r%dc%d' % (view, ri + 1, ci + 1)
            x0 = min(p['bb'][0] for p in ps); x1 = max(p['bb'][2] for p in ps)
            y0 = min(p['bb'][1] for p in ps); y1 = max(p['bb'][3] for p in ps)
            cw = x1 - x0
            ps = sorted(ps, key=lambda p: (p['bb'][1], p['bb'][0]))
            # group the pieces into rows of content by vertical overlap
            groups, cur, ymax = [], [], -1e9
            for p in ps:
                if cur and p['bb'][1] > ymax + 2:
                    groups.append(cur); cur = []; ymax = -1e9
                cur.append(p); ymax = max(ymax, p['bb'][3])
            if cur:
                groups.append(cur)

            def whites(g):
                return sum(1 for p in g if p['fill'].upper() == '#FFFFFF')

            def widest(g):
                return max(p['bb'][2] for p in g) - min(p['bb'][0] for p in g)

            def split_colour(g):
                b = [p for p in g if p['fill'].upper() == '#6B3410'
                     and (p['bb'][2] - p['bb'][0]) >= 0.22 * cw]
                e = [p for p in g if p not in b]
                # a brown piece that lies inside the brow's own ink is part of the brow, however
                # narrow it is. Without this the brow's inner tips went into the eyes file and
                # were drawn a second time at the eye's scale, which reads as a torn brow.
                if b and e:
                    fills = {}
                    for p in b:
                        fills.setdefault(p['fill'], []).append(p['d'])
                    probe, pbox = render(fills, 'probe_brow')
                    bmask = probe[..., 3] > 0
                    moved = []
                    for p in list(e):
                        if p['fill'].upper() != '#6B3410':
                            continue
                        pcrop, pbox2 = render({p['fill']: [p['d']]}, 'probe_piece')
                        pm = pcrop[..., 3] > 0
                        ox, oy = pbox2[0] - pbox[0], pbox2[1] - pbox[1]
                        tot = int(pm.sum())
                        if tot == 0:
                            continue
                        inside = 0
                        for yy, xx in zip(*np.where(pm)):
                            by, bx = yy + oy, xx + ox
                            if 0 <= by < bmask.shape[0] and 0 <= bx < bmask.shape[1] and bmask[by, bx]:
                                inside += 1
                        if inside / tot > 0.85:
                            moved.append(p)
                    for p in moved:
                        e.remove(p); b.append(p)
                return b, e

            if len(groups) == 1:
                brow, eyes = split_colour(groups[0]); mouth = []
            else:
                wi = [whites(g) for g in groups]
                eye_i = max(range(len(groups)), key=lambda i: (wi[i], widest(groups[i])))
                brow, eyes, mouth = [], [], []
                for i, g in enumerate(groups):
                    if i == eye_i:
                        if i == 0:
                            b, e = split_colour(g)
                            brow += b; eyes += e
                        else:
                            eyes += g
                    elif i < eye_i:
                        brow += g
                    else:
                        mouth += g
                if not eyes:
                    b, e = split_colour(groups[0]); brow = b; eyes = e
            entry = {'cell': cid, 'row': ri + 1, 'col': ci + 1, 'view': view, 'layers': {}}
            for band, sel in (('brow', brow), ('eyes', eyes), ('mouth', mouth)):
                if not sel:
                    continue
                by_fill = {}
                for p in sel:
                    by_fill.setdefault(p['fill'], []).append(p['d'])
                crop, box = render(by_fill, '%s_%s' % (cid, band))
                fn = '%s_%s.png' % (cid, band)
                Image.fromarray(crop).save(os.path.join(OUT, fn))
                entry['layers'][band] = {'file': fn,
                                         'ink': [int(crop.shape[1]), int(crop.shape[0])],
                                         'at': [box[0], box[1]],
                                         'pieces': len(sel),
                                         'colours': sorted(by_fill)}
            entry['ink'] = [int(x0), int(y0), int(x1), int(y1)]
            entry['ink_size'] = [int(x1 - x0), int(y1 - y0)]
            index['cells'].append(entry)

    json.dump(index, open(os.path.join(OUT, 'index_raw.json'), 'w'), indent=1, default=int)
    print('\ncells', len(index['cells']),
          'front', sum(1 for c in index['cells'] if c['view'] == 'front'),
          'side', sum(1 for c in index['cells'] if c['view'] == 'side'))
    for c in index['cells']:
        print(c['cell'], 'ink', c['ink_size'],
              {k: (v['ink'], v['pieces']) for k, v in c['layers'].items()})


if __name__ == '__main__':
    main()
