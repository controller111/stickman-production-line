import os
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
import qanaa_heads as Q


def boxes(im):
    a = np.asarray(im.convert('RGB')).astype(int)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    skin = (R > 170) & (G > 110) & (G < 190) & (B < 110) & (R - B > 90)
    hair = (R > 25) & (R < 135) & (G > 8) & (G < 95) & (B < 80) & (R - B > 20)
    out = {}
    for k, m in (('skin', skin), ('hair', hair)):
        ys, xs = np.nonzero(m)
        out[k] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(ys) else None
    return out


def line(v, b):
    sk, ha = b['skin'], b['hair']
    fw = float(sk[2] - sk[0]); fh = float(sk[3] - sk[1])
    print(' %-5s face %s  hair %s  hairW/faceW %.2f  hairTopAbove %.2f  hairBotBelow %.2f' % (
        v, sk, ha, (ha[2] - ha[0]) / fw, (sk[1] - ha[1]) / fh, (ha[3] - sk[3]) / fh))


ref = Image.open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'films', 'qanaa', 'assets', 'source', 'card_wig_ref.jpg'))
print('HIS new reference')
for i, (x0, x1) in enumerate([(0, 683), (683, 1366), (1366, 2048)]):
    line(['front', 'side', 'back'][i], boxes(ref.crop((x0, 0, x1, ref.height))))
print('OURS')
for v in ('front', 'side', 'back'):
    layers = [Q.base_layer(v), Q.hair_cut_layer(v), Q.ears_layer(v)]
    if v != 'back':
        layers += [Q.eyes_layer('girl', v), Q.mouth_layer('neutral', v)]
    line(v, boxes(Q.compose(layers)))
