"""Head layers cut from the approved drawing: face (box, ears-free), hair, and three mouth states. PNGs are written once
to characters/slim/head/ and can be replaced by hand; the engine only reads them."""
import os, json, numpy as np, cv2
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, 'characters', 'slim', 'head')
SPEC = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'spec.json')))
CROP = {'front': (20, 45, 385, 413), "side": (398, 45, 750, 413), "back": (770, 45, 1135, 413)}
MOUTH = {'front': (150, 352, 214, 400), 'side': (672, 355, 701, 398)}
EYES = {'front': (150, 258, 280, 340), 'side': (660, 252, 697, 338)}

def cut():
    sheet = np.array(Image.open(os.path.join(ROOT, 'ref', 'turnaround.png')).convert('RGB'))
    for view, (x0, y0, x1, y1) in CROP.items():
        a = sheet[y0:y1, x0:x1].copy(); h, w = a.shape[:2]
        light = (a.min(2) > 225).astype(np.uint8)
        _, lab = cv2.connectedComponents(light, connectivity=4)
        edge = set(lab[0])|set(lab[-1])|set(lab[:, 0])|set(lab[:, -1])
        alpha = np.where(np.isin(lab, list(edge-{0})) & (light > 0), 0, 255).astype(np.uint8)
        alpha[-2:, :] = np.where(sheet[y1-2:y1, x0:x1].max(2) < 120, alpha[-2:, :], 0)    # the neck below the chin stays out
        dark = (a.max(2) < 75).astype(np.uint8)
        core = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
        hair = cv2.dilate(core, np.ones((9, 9), np.uint8)) & dark
        n, l, st, _ = cv2.connectedComponentsWithStats(hair)
        hair = (l == 1+np.argmax(st[1:, 4])).astype(np.uint8)
        full = np.dstack([a, alpha])
        nomouth = a.copy()
        for name, boxes in (('mouth', MOUTH),):
            if view not in boxes: continue
            bx0, by0, bx1, by1 = boxes[view]
            region = np.zeros((h, w), np.uint8); region[by0-y0:by1-y0, bx0-x0:bx1-x0] = 1
            sub = a.astype(int)
            skin = (sub[..., 0] > 170) & (sub[..., 1] > 100) & (sub[..., 2] < 110)
            m = cv2.dilate(((~skin) & (alpha > 0) & (region > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) & region
            nomouth = cv2.inpaint(a, m*255, 5, cv2.INPAINT_TELEA)
            ys, xs = np.nonzero(m)
            if len(ys):
                piece = np.dstack([a, (m*255).astype(np.uint8)])[ys.min():ys.max()+1, xs.min():xs.max()+1]
                for state, k in (('open', 1.0), ('half', 0.55), ('closed', 0.0)):
                    layer = np.zeros((h, w, 4), np.uint8)
                    if k:
                        r = cv2.resize(piece, (piece.shape[1], max(3, int(piece.shape[0]*k))), interpolation=cv2.INTER_AREA)
                        layer[ys.min():ys.min()+r.shape[0], xs.min():xs.min()+r.shape[1]] = r
                    else:
                        p0 = (int(xs.min())+2, int(ys.min())+6); p2 = (int(xs.max())-2, int(ys.min())+3); p1 = ((p0[0]+p2[0])//2, int(ys.min())+10)
                        cv2.polylines(layer, [np.array([p0, p1, p2])], False, (40, 20, 18, 255), 4, cv2.LINE_AA)
                    Image.fromarray(layer).save(os.path.join(DIR, '%s_mouth_%s.png' % (view, state)))
        Image.fromarray(np.dstack([nomouth, alpha])).save(os.path.join(DIR, view+'_head.png'))
        hl = full.copy(); hl[..., 3] = np.minimum(alpha, hair*255)
        Image.fromarray(hl).save(os.path.join(DIR, view+'_hair.png'))

_c = {}
def layer(name):
    if name not in _c:
        p = os.path.join(DIR, name+'.png')
        if not os.path.exists(os.path.join(DIR, 'front_head.png')): cut()
        _c[name] = np.asarray(Image.open(p).convert('RGBA')).astype(np.float32) if os.path.exists(p) else None
    return _c[name]

def compose(view, mouth='closed'):
    """-> (RGBA float, pivot px (chin centre), pixels per H)"""
    out = layer(view+'_head').copy()
    m = layer('%s_mouth_%s' % (view, mouth))
    if m is not None:
        a = m[..., 3:4]/255.0; out[..., :3] = m[..., :3]*a+out[..., :3]*(1-a)
    px, py = SPEC['head_pivot_px'][view]
    return out, (px-CROP[view][0], py-CROP[view][1]), 1166.0
