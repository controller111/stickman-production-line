"""The neck, added to the torso sprite when it is loaded (the torso PNGs themselves are not edited).
A short skin column from the collar up past the chin line: it hides the neck joint ring, sits behind the head,
tapers slightly toward the chin and has no line across its top."""
import numpy as np
from PIL import Image, ImageDraw

SKIN, SHADE, INK = (244, 160, 50), (214, 128, 34), (20, 16, 18)     # the skin of the three-view drawing
W_COLLAR, W_CHIN = 0.074, 0.064                                      # widths, fractions of H
UP, DOWN = 0.050, 0.026                                              # above / below the neck joint

def add_neck(img, anchor, neck_y, hp=1200):
    """img: straight RGBA uint8, anchor: hip pivot px in img, neck_y: joint row relative to the hip (H, negative = up)
    -> (new image, new anchor)"""
    ss = 3; pad = int((UP+0.02)*hp)
    base = Image.new('RGBA', (img.shape[1], img.shape[0]+pad)); base.paste(Image.fromarray(img), (0, pad))
    layer = Image.new('RGBA', (base.width*ss, base.height*ss)); d = ImageDraw.Draw(layer)
    nx, ny = anchor[0], anchor[1]+pad+neck_y*hp
    P = lambda x, y: ((nx+x*hp)*ss, (ny+y*hp)*ss)
    a, b = W_CHIN/2, W_COLLAR/2
    outline = [P(-a, -UP), P(-b, DOWN-0.008), P(-b*0.6, DOWN), P(b*0.6, DOWN), P(b, DOWN-0.008), P(a, -UP)]
    d.polygon(outline, fill=SKIN+(255,))
    d.polygon([P(a*0.55, -UP), P(a, -UP), P(b, DOWN-0.008), P(b*0.6, DOWN), P(b*0.4, DOWN)], fill=SHADE+(255,))
    d.line(outline, fill=INK+(255,), width=int(0.0036*hp*ss), joint='curve')          # open at the top
    base.alpha_composite(layer.resize(base.size, Image.LANCZOS))
    return np.array(base), (anchor[0], anchor[1]+pad)
