"""Head = one whole drawing (hair, face, covering), swapped on the neck pivot. The default is a plain placeholder drawn by code,
so the line runs with no image at all. A real head is a PNG (transparent background) plus its neck anchor."""
import numpy as np, cv2, os, json
from PIL import Image
from .kit import Cv, poly, chaikin, ORANGE, ORANGE_SH, BLACK

def placeholder(hp=1200):
    """orange square head facing right with black hair; returns (rgba, neck_anchor_px)"""
    c=Cv(hp,-0.36,-0.52,0.34,0.02)                    # origin = neck pivot
    face=[(-0.150,-0.395),(0.172,-0.395),(0.172,-0.020),(-0.150,-0.020)]
    c.paint(poly(c,face),ORANGE,ORANGE_SH,dx=0.016)
    ear=[(-0.110,-0.250),(-0.060,-0.250),(-0.060,-0.150),(-0.110,-0.150)]; c.paint(poly(c,ear),ORANGE,ORANGE_SH,dx=0.008)
    hair=[(-0.230,-0.300),(-0.200,-0.440),(-0.110,-0.510),(0.040,-0.520),(0.190,-0.470),(0.172,-0.400),(0.080,-0.370),(0.010,-0.330),(-0.040,-0.280),(-0.080,-0.190),(-0.150,-0.170),(-0.215,-0.200)]
    c.paint(poly(c,chaikin(hair,2)),BLACK,None)
    c.paint(c.mask(lambda d,P: d.ellipse([*P(0.110,-0.255),*P(0.132,-0.205)],fill=255)),BLACK,None,outline=0.0002)   # eye
    c.paint(c.mask(lambda d,P: d.line([P(0.100,-0.095),P(0.150,-0.095)],fill=255,width=int(0.006*hp*3))),(190,70,80),None,outline=0.0002)  # mouth
    img,org=c.finish(); return img,(org[0],org[1])

def load(path=None, hp=1200, src_scale=1.0):
    """path: PNG with alpha; anchor from path.replace('.png','.json') {"neck":[x,y]} in source px; src_scale: hp-per-source-px"""
    if path and os.path.exists(path):
        im=np.array(Image.open(path).convert('RGBA')); a=json.load(open(os.path.splitext(path)[0]+'.json'))['neck']
        return im,(a[0],a[1])
    d=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','assets','head_default_side.png')
    if os.path.exists(d):
        a=json.load(open(d.replace('.png','.json')))['neck']; return np.array(Image.open(d).convert('RGBA')),(a[0],a[1])
    return placeholder(hp)
