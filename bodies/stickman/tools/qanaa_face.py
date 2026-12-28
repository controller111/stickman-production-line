#!/usr/bin/env python3
"""The channel's standard head, assembled from swappable layers.

Fixed on every video: the square base head, its ears, the eyes and the mouth.
Variable per video: the wig (his vector, or one of the built-in hair layers) and the clothes.
Nothing here is baked into a character; a head for a video is a composition of layers.

Layer order, one shared canvas per view:  base, hair, ears, eyes, brows, mouth.

    python tools/qanaa_face.py install girl --hair wig      # one head per state, for the engine
    python tools/qanaa_face.py states                       # list what can be swapped
    python tools/qanaa_face.py blink 96 24                  # the eye state per frame, two blinks

States are written as <out>/<state>/<view>_head.png with a crop.json next to them, which is what
head.py reads: point headlib.DIR at a state directory and set headlib.CROP from crop.json.
No engine file is edited.
"""
import json, math, os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import qanaa_heads as H                      # his wig on the square canvas, and the layer builders
from stickman import head as headlib         # read-only, for the pivot the engine uses

SQ = os.path.join(REPO, 'heads', 'square')
SPEC = json.load(open(os.path.join(ROOT, 'characters', 'slim', 'spec.json')))
REF_FACE_W = 276.0                           # the face width the engine's own head layer has
NECK_DROP = {'front': 2.0, 'side': 30.0, 'back': 18.0}   # layer px the head is dropped so the chin meets the collar, per view
VIEWS = ('front', 'side', 'back')

HAIR = ('wig', 'long', 'short', None)
EYES = ('girl', 'boy', 'closed', 'sleepy', 'crying')
MOUTH = ('neutral', 'smile', 'open', 'sad', 'laugh', 'tongue', 'o')
BROWS = (None, 'thick', 'thin')


def _open(*parts):
    p = os.path.join(SQ, *parts)
    return Image.open(p).convert('RGBA') if os.path.exists(p) else None


def layer_base(view):
    return _open('base', view + '.png')


def layer_ears(view):
    return _open('ears', view + '.png')


def layer_eyes(view, kind='girl'):
    if view == 'back':
        return None
    return _open('eyes', '%s.%s.png' % (kind, view))


def layer_brows(view, kind='thick'):
    if view == 'back' or not kind:
        return None
    return _open('brows', '%s.%s.png' % (kind, view))


def layer_mouth(view, kind='neutral'):
    if view == 'back':
        return None
    return _open('mouth', '%s.%s.png' % (kind, view))


def layer_hair(view, kind=None):
    """the wig is one of the variable layers: his vector, a built-in mass, or nothing at all"""
    if kind is None:
        return None
    if kind == 'wig':
        return H.hair_cut_layer(view)
    return _open('hair', kind, view + '.png')


def head(view, hair=None, eyes='girl', mouth='neutral', brows=None):
    """one head for one video: base + [wig] + ears + eyes + brows + mouth"""
    layers = [layer_base(view), layer_hair(view, hair), layer_ears(view),
              layer_eyes(view, eyes), layer_brows(view, brows), layer_mouth(view, mouth)]
    layers = [l for l in layers if l is not None]
    out = Image.new('RGBA', layers[0].size, (0, 0, 0, 0))
    for l in layers:
        out.alpha_composite(l)
    return out


def _face_width(view):
    """the base head's own face width, the ruler everything is scaled by.
    H._face_box takes the widest single-row run, so the ear tabs do not count as face."""
    try:
        return float(H._face_box(layer_base(view))['w'])
    except Exception:
        a = np.array(layer_base(view)); m = a[..., 3] > 128
        xs = np.nonzero(m.any(0))[0]
        return float(xs.max() - xs.min() + 1)


def scale_for(view='front'):
    return REF_FACE_W / _face_width(view)


def crop_for(f=None, view='front'):
    """where the engine has to crop the layer so the chin lands on the neck"""
    f = f or scale_for(view)
    neck = json.load(open(os.path.join(SQ, 'base', view + '.json')))['neck']
    px, py = SPEC['head_pivot_px'][view]
    # the base head's neck point sits above the collar, which leaves an orange column under the
    # chin; drop the layer so his chin line meets the collar the way it does in his plates
    return [px - neck[0] * f, py - neck[1] * f + NECK_DROP.get(view, 0.0)]


STATES = {
    # name              hair    eyes       mouth      brows
    'open':           dict(eyes='girl', mouth='neutral'),
    'blink':          dict(eyes='closed', mouth='neutral'),
    'blink_half':     dict(eyes='sleepy', mouth='neutral'),
    'talk_open':      dict(eyes='girl', mouth='open'),
    'talk_half':      dict(eyes='girl', mouth='smile'),
    'sad':            dict(eyes='girl', mouth='sad'),
    'laugh':          dict(eyes='closed', mouth='laugh'),
    'cry':            dict(eyes='crying', mouth='open'),
}


def install(out, hair=None, states=None, brows=None, views=VIEWS):
    """write one head per state, for the engine to read"""
    states = states or STATES
    f = scale_for('front')
    crop = {v: crop_for(f, v) for v in views}
    made = []
    for name, st in states.items():
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        for v in views:
            im = head(v, hair=hair, brows=brows, **st)
            im = im.resize((max(1, int(round(im.width * f))), max(1, int(round(im.height * f)))), Image.LANCZOS)
            a = np.array(im)
            import cv2
            a[..., 3] = cv2.erode(a[..., 3], np.ones((3, 3), np.uint8))
            Image.fromarray(a).save(os.path.join(d, v + '_head.png'))
        json.dump(crop, open(os.path.join(d, 'crop.json'), 'w'))
        made.append(d)
    return made, crop


def blink(n_frames, fps=24, at=None):
    """the eye state per frame: two or three frames at the line, off the metronome"""
    at = at or [int(n_frames * 0.33), int(n_frames * 0.71)]
    out = ['open'] * n_frames
    for b in at:
        for k, st in enumerate(('blink_half', 'blink', 'blink', 'blink_half')):
            if 0 <= b + k < n_frames:
                out[b + k] = st
    return out


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'states'
    if cmd == 'states':
        print('hair :', HAIR)
        print('eyes :', EYES)
        print('mouth:', MOUTH)
        print('brows:', BROWS)
        print('named states:', ', '.join(STATES))
    elif cmd == 'install':
        name = sys.argv[2] if len(sys.argv) > 2 else 'girl'
        hair = sys.argv[4] if len(sys.argv) > 4 else 'wig'
        out = os.path.join(ROOT, 'out', 'heads', name)
        made, crop = install(out, hair=hair)
        print('wrote', len(made), 'states into', out)
        print('crop', crop)
    elif cmd == 'blink':
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 96
        fps = int(sys.argv[3]) if len(sys.argv) > 3 else 24
        print(blink(n, fps))


if __name__ == '__main__':
    main()
