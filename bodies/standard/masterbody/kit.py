"""Draws every body piece from the numbers in spec.md. Pieces are straight and vertical, flat colours, black outline,
an orange joint ring with a black pin at BOTH ends of every limb piece. Nothing is read from disk."""
import numpy as np, cv2, math
from PIL import Image, ImageDraw

SS = 3
OL = 0.0040
ORANGE=(255,152,32); ORANGE_SH=(226,122,16); GREY=(194,187,188); GREY_SH=(165,158,159); BLACK=(20,16,18); PIN=(70,35,10)
SOLE=(236,236,236); LACE=(205,205,205); SHOE=(38,36,40); SHOE_SH=(24,22,26)
TEMPLATE_FILL=(214,224,236); TEMPLATE_SH=None
RING_D=0.046; PIN_D=0.0085

class Cv:
    def __init__(s, hp, x0, y0, x1, y1):
        s.hp=hp; s.x0,s.y0=x0,y0; s.w=int((x1-x0)*hp*SS); s.h=int((y1-y0)*hp*SS); s.img=np.zeros((s.h,s.w,4),np.uint8)
    def P(s,x,y): return ((x-s.x0)*s.hp*SS, (y-s.y0)*s.hp*SS)
    def mask(s, fn):
        m=Image.new('L',(s.w,s.h),0); fn(ImageDraw.Draw(m),s.P); return np.array(m)>127
    def paint(s, m, color, shade=None, dx=0.010, outline=OL):
        k=max(1,int(outline*s.hp*SS)); ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
        inner=cv2.erode(m.astype(np.uint8),ker)>0
        s.img[m]=(*BLACK,255); s.img[inner]=(*color,255)
        if shade is not None:
            d=max(1,int(dx*s.hp*SS)); s.img[inner & ~np.roll(inner,-d,axis=1)]=(*shade,255)
    def ring(s,x,y):
        r=RING_D/2*s.hp*SS; cx,cy=s.P(x,y)
        s.paint(s.mask(lambda d,P: d.ellipse([cx-r,cy-r,cx+r,cy+r],fill=255)),ORANGE,outline=OL*0.9)
        pr=PIN_D/2*s.hp*SS; yy,xx=np.ogrid[:s.h,:s.w]; s.img[(xx-cx)**2+(yy-cy)**2<=pr*pr]=(*PIN,255)
    def finish(s):
        """-> (RGBA uint8 array, (origin_x_px, origin_y_px))"""
        f=s.img.astype(np.float32); f[...,:3]*=f[...,3:4]/255.0
        o=cv2.resize(f,(s.w//SS,s.h//SS),interpolation=cv2.INTER_AREA); al=o[...,3:4]
        rgb=np.where(al>1e-3,o[...,:3]/np.maximum(al/255.0,1e-3),0)
        return np.dstack([np.clip(rgb,0,255),al]).astype(np.uint8), (-s.x0*s.hp/1.0, -s.y0*s.hp/1.0)

def smoothstep(t): return t*t*(3-2*t)
def tube(c, y0, y1, w0, w1, cx0=0.0, cx1=0.0, bulge=0.0, n=60):
    L=[];R=[]
    for i in range(n+1):
        t=i/n; y=y0+(y1-y0)*t; w=w0+(w1-w0)*smoothstep(t); cx=cx0+(cx1-cx0)*t
        b=bulge*(math.sin(math.pi*t)**1.6)*(1.0-0.5*t)
        L.append((cx-w/2-b,y)); R.append((cx+w/2,y))
    pts=L+R[::-1]
    def fn(d,P):
        d.polygon([P(*p) for p in pts],fill=255)
        for (cx,cy,w) in ((cx0,y0,w0),(cx1,y1,w1)): d.ellipse([*P(cx-w/2,cy-w/2),*P(cx+w/2,cy+w/2)],fill=255)
    return c.mask(fn)

def chaikin(pts,it=3):
    pts=list(pts)
    for _ in range(it):
        new=[]
        for i in range(len(pts)):
            p=pts[i]; q=pts[(i+1)%len(pts)]
            new+=[(0.75*p[0]+0.25*q[0],0.75*p[1]+0.25*q[1]),(0.25*p[0]+0.75*q[0],0.25*p[1]+0.75*q[1])]
        pts=new
    return pts
def poly(c,pts): return c.mask(lambda d,P: d.polygon([P(*p) for p in pts],fill=255))

# ---------------- hands (origin = wrist centre, hanging down, front = +x) ----------------
def _hand_relaxed(c, wy, finger=0.116):
    hp=[(-0.020,0.012),(0.022,0.012),(0.038,0.030),(0.043,0.054),(0.038,0.074),(0.036,0.096),(0.028,finger-0.002),(0.015,finger),(0.008,finger-0.014),(0.006,0.082),(-0.008,0.086),(-0.026,0.080),(-0.040,0.064),(-0.046,0.048),(-0.040,0.030)]
    return poly(c,[(x,y+wy) for x,y in chaikin(hp,3)])
def _hand_point(c, wy):                     # index finger straight and long, other fingers curled
    hp=[(-0.020,0.012),(0.022,0.012),(0.038,0.030),(0.043,0.054),(0.040,0.074),(0.038,0.100),(0.034,0.146),(0.026,0.152),(0.018,0.146),(0.014,0.100),(0.010,0.088),(-0.008,0.090),(-0.026,0.082),(-0.040,0.064),(-0.046,0.048),(-0.040,0.030)]
    return poly(c,[(x,y+wy) for x,y in chaikin(hp,3)])
def _hand_fist(c, wy):
    hp=[(-0.028,0.012),(0.026,0.012),(0.042,0.030),(0.048,0.056),(0.042,0.082),(0.020,0.096),(-0.010,0.098),(-0.034,0.088),(-0.046,0.062),(-0.042,0.032)]
    return poly(c,[(x,y+wy) for x,y in chaikin(hp,3)])
def _hand_open(c, wy):
    def fn(d,P):
        def el(cx,cy,rx,ry): d.ellipse([*P(cx-rx,cy-ry),*P(cx+rx,cy+ry)],fill=255)
        el(0.002,wy+0.040,0.037,0.036)
        w=int(0.0205*c.hp*SS)
        for ang,ln in ((-24,0.064),(-8,0.074),(8,0.070),(24,0.056)):         # four fingers fanning down
            a=math.radians(ang); x0,y0=0.002+0.026*math.sin(a)*1.0,wy+0.056; x1,y1=x0+ln*math.sin(a),y0+ln*math.cos(a)
            d.line([P(x0,y0),P(x1,y1)],fill=255,width=w); el(x1,y1,0.0102,0.0102)
        d.line([P(-0.026,wy+0.040),P(-0.058,wy+0.074)],fill=255,width=int(0.0225*c.hp*SS)); el(-0.058,wy+0.074,0.0112,0.0112)   # thumb
    return c.mask(fn)

HAND_STATES=('relaxed','fist','point','open')
def build_hand(state, hp):
    c=Cv(hp,-0.09,-0.04,0.09,0.20); m={'relaxed':_hand_relaxed,'point':_hand_point,'fist':_hand_fist,'open':_hand_open}[state](c,0.0)
    c.paint(m,ORANGE,ORANGE_SH,dx=0.009)
    if state=='relaxed':
        c.paint(c.mask(lambda d,P: d.arc([*P(-0.012,0.056),*P(0.030,0.098)],195,335,fill=255,width=int(0.0030*hp*SS))),BLACK,outline=0.0002)
    if state=='fist':
        for x in (-0.016,0.004,0.024):
            c.paint(c.mask(lambda d,P,x=x: d.line([P(x,0.066),P(x+0.002,0.094)],fill=255,width=int(0.0030*hp*SS))),BLACK,outline=0.0002)
    return c.finish()

# ---------------- the kit ----------------
def build(spec, hp=1200, template=False):
    """-> dict name -> (rgba, origin_px). Local origin of every piece is its proximal joint (hip centre for the torso)."""
    Ln=spec['lengths']; Y=spec['y']; UA,FA,TH,SH=Ln['upper_arm'],Ln['forearm'],Ln['thigh'],Ln['shin']
    sole_off=Y['sole']-Y['ankle']
    body=(TEMPLATE_FILL,None) if template else (GREY,GREY_SH)
    out={}
    c=Cv(hp,-0.08,-0.07,0.08,TH+0.07); m=tube(c,0.0,TH,0.092,0.066,cx0=0.004); c.paint(m,*body); c.ring(0,0); c.ring(0,TH); out['thigh']=c.finish()
    c=Cv(hp,-0.08,-0.06,0.08,SH+0.06); m=tube(c,0.0,SH,0.066,0.045,bulge=0.016); c.paint(m,*body); c.ring(0,0); c.ring(0,SH); out['shin']=c.finish()
    c=Cv(hp,-0.08,-0.04,0.16,sole_off+0.03)
    up=[(-0.046,-0.012),(0.030,-0.012),(0.036,0.004),(0.070,0.016),(0.104,0.030),(0.117,0.048),(0.116,0.066),(-0.048,0.066),(-0.052,0.030)]
    shoe_fill=(TEMPLATE_FILL,None) if template else (SHOE,SHOE_SH)
    c.paint(poly(c,chaikin(up,2)),*shoe_fill,dx=0.008)
    sole=[(-0.052,0.058),(0.118,0.058),(0.121,0.066),(0.115,sole_off),(-0.048,sole_off),(-0.054,0.066)]
    c.paint(poly(c,chaikin(sole,2)),SOLE if not template else (240,244,248),outline=OL*0.9)
    if not template:
        for i in range(3):
            x=0.012+i*0.016; c.paint(c.mask(lambda d,P,x=x: d.line([P(x,0.003),P(x+0.012,0.020)],fill=255,width=int(0.0045*hp*SS))),LACE,outline=OL*0.5)
    out['foot']=c.finish()
    c=Cv(hp,-0.06,-0.06,0.06,UA+0.06); c.paint(tube(c,0.0,UA,0.058,0.050),*body,dx=0.008); c.ring(0,0); c.ring(0,UA); out['upper_arm']=c.finish()
    c=Cv(hp,-0.07,-0.06,0.07,FA+0.06); c.paint(tube(c,0.0,FA,0.050,0.040),*body,dx=0.007); c.ring(0,0); c.ring(0,FA); out['forearm']=c.finish()
    c=Cv(hp,-0.16,-0.30,0.16,0.08)
    t=[(-0.022,-0.272),(0.030,-0.272),(0.034,-0.252),(0.062,-0.236),(0.088,-0.196),(0.090,-0.150),(0.078,-0.085),(0.082,-0.040),(0.096,0.002),(0.098,0.040),(0.078,0.062),(0.000,0.070),(-0.080,0.060),(-0.106,0.020),(-0.110,-0.016),(-0.086,-0.060),(-0.072,-0.110),(-0.090,-0.170),(-0.082,-0.220),(-0.052,-0.246),(-0.024,-0.256)]
    c.paint(poly(c,chaikin([(x*0.90,y) for x,y in t],3)),*body,dx=0.012); out['torso']=c.finish()
    if not template:
        for s in HAND_STATES: out['hand_'+s]=build_hand(s,hp)
    return out

def template_sheet(spec, size=(4096,2304), hp=1200):
    """Silhouette templates at H=hp px, ready to be given to an image generator: paint the outfit INSIDE these shapes."""
    K=build(spec,hp,template=True); names=['torso','thigh','shin','foot','upper_arm','forearm']
    sheet=np.full((size[1],size[0],3),255,np.uint8); pos={}; x=140; y=140; rowh=0
    order=[('torso',0),('thigh',0),('thigh',0),('shin',0),('shin',0)]
    layout=[('torso',140,140),('thigh',760,140),('thigh',1100,140),('shin',1500,140),('shin',1850,140),('foot',2200,140),
            ('upper_arm',140,1000),('upper_arm',500,1000),('forearm',860,1000),('forearm',1220,1000)]
    for name,px,py in layout:
        img,org=K[name]; h,w=img.shape[:2]
        if px+w>size[0] or py+h>size[1]: continue
        a=img[...,3:4]/255.0; reg=sheet[py:py+h,px:px+w]; reg[:]=(img[...,:3]*a+reg*(1-a)).astype(np.uint8)
        pos.setdefault(name,[]).append(dict(x=px,y=py,w=w,h=h,origin=[org[0]+px,org[1]+py]))
    return sheet,pos
