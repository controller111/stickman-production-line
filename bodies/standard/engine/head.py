"""Composes a head from layers listed in assets/head/manifest.json. All placement is slot(base) - pivot(layer)."""
import os, json, numpy as np
from PIL import Image
from . import head_art

ORIGIN = (432, 672)          # neck pivot inside the composed canvas, px at 1200 px/H
SIZE = (864, 900)            # canvas w, h

def manifest():
    head_art.draw_all()
    return json.load(open(os.path.join(head_art.OUT, 'manifest.json'), encoding='utf-8'))

_cache = {}
def layer(path):
    if path not in _cache:
        a = np.asarray(Image.open(os.path.join(head_art.OUT, path)).convert('RGBA')).astype(np.float32)
        a[..., :3] *= a[..., 3:4]/255.0; _cache[path] = a
    return _cache[path]

def compose(view, mouth='closed', eyes='neutral', brows='neutral', hair='wig_short', headwear=None, mask=False, glasses=False):
    """-> (premultiplied float RGBA, {'neck': (x, y), 'pixels_per_H': 1200})"""
    M = manifest(); hp = M['pixels_per_H']
    names = ['base', 'mouth_'+mouth, 'eyes_'+eyes, 'brows_'+brows]
    if view != 'side': names.append('ears')
    if mask: names.append('mask')
    if glasses: names.append('glasses')
    if headwear: names.append(headwear)
    if hair and not (headwear and M['layers'][headwear].get('hides_hair')): names.append(hair)
    out = np.zeros((SIZE[1], SIZE[0], 4), np.float32)
    for n in sorted(names, key=lambda n: M['layers'][n]['z']):
        e = M['layers'][n]
        if view not in e['views']: continue          # e.g. no eyes or mouth seen from behind
        v = e['views'][view]; img = layer(v['png']); sx, sy = M['slots'][view][e['slot']]
        x = int(round(ORIGIN[0]+sx*hp-v['pivot_px'][0])); y = int(round(ORIGIN[1]+sy*hp-v['pivot_px'][1]))
        roi = out[y:y+img.shape[0], x:x+img.shape[1]]; roi[:] = img+roi*(1-img[..., 3:4]/255.0)
    return out, {'neck': ORIGIN, 'pixels_per_H': hp}

def save_png(view, path, **kw):
    """straight-alpha PNG + .json neck anchor (the format the side rig already loads)"""
    img, meta = compose(view, **kw); a = img[..., 3:4]
    rgb = np.where(a > 0, img[..., :3]*255.0/np.maximum(a, 1e-3), 0)
    Image.fromarray(np.dstack([np.clip(rgb, 0, 255), a]).round().astype(np.uint8)).save(path)
    json.dump({'neck': list(meta['neck'])}, open(os.path.splitext(path)[0]+'.json', 'w'))
