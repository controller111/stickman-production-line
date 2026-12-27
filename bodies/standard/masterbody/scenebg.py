"""Procedural park background with parallax, ground, contact shadow, vignette, grade, grain. Self contained."""
import math, random, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter

W, H = 1920, 1080
TW = 2400
BASE_K = 0.909            # screen px per world unit at zoom 1 (character 726 world units = 660 px)
CAM_Y0 = -401.5

def make_layers():
    rnd = random.Random(7); L = {}
    sky = np.zeros((H, W, 3), np.float32)
    top = np.array([92,150,225],np.float32); mid = np.array([160,205,245],np.float32); hor = np.array([255,226,190],np.float32)
    for y in range(H):
        t = y/700
        c = top+(mid-top)*min(t*1.6,1) if t < 0.62 else mid+(hor-mid)*min((t-0.62)/0.38,1)
        sky[y] = c if y < 700 else hor
    yy, xx = np.mgrid[0:H, 0:W]
    sun = np.exp(-(((xx-1500)**2+(yy-430)**2)/(2*170**2)))[...,None]
    L['sky'] = np.clip(sky+sun*np.array([60,45,10]),0,255)
    def tile_layer(fn, blur=0):
        im = Image.new('RGBA',(TW,H),(0,0,0,0)); fn(ImageDraw.Draw(im))
        if blur: im = im.filter(ImageFilter.GaussianBlur(blur))
        a = np.array(im).astype(np.float32); a[...,:3] *= a[...,3:4]/255.0
        return np.concatenate([a,a,a],1)
    def hills(d):
        pts=[(0,H)]+[(x,585+38*math.sin(x/TW*4*math.pi)+22*math.sin(x/TW*10*math.pi+1)) for x in range(0,TW+1,20)]+[(TW,H)]
        d.polygon(pts,fill=(150,172,210,255))
    L['hills'] = (tile_layer(hills,2.0),0.06)
    def city(d):
        x=0
        while x<TW:
            w=rnd.randint(70,150); h=rnd.randint(120,330); col=rnd.choice([(128,148,186),(118,138,178),(138,156,192)])
            d.rectangle([x,700-h,x+w,700],fill=col+(255,))
            for wy in range(700-h+14,690,26):
                for wx in range(x+10,x+w-14,22):
                    if rnd.random()<0.55: d.rectangle([wx,wy,wx+9,wy+12],fill=(235,225,190,255))
            x+=w+rnd.randint(0,24)
    L['city'] = (tile_layer(city,1.2),0.18)
    def trees(d):
        x=60
        while x<TW:
            r=rnd.randint(70,110); th=rnd.randint(120,170)
            d.rectangle([x-9,740-th,x+9,740],fill=(92,66,48,255))
            for dx,dy,rr in ((0,-th,r),(-r*0.6,-th+r*0.35,r*0.75),(r*0.6,-th+r*0.3,r*0.8)):
                d.ellipse([x+dx-rr,740+dy-rr,x+dx+rr,740+dy+rr],fill=(66+rnd.randint(0,12),140+rnd.randint(0,16),98,255))
            x+=rnd.randint(260,420)
    L['trees'] = (tile_layer(trees,0.8),0.45)
    return L

def compose(L, cam_x, cam_y, z):
    k = z*BASE_K
    bg = L['sky'].copy()
    for name in ('hills','city','trees'):
        arr,f = L[name]; sx=(cam_x*f*BASE_K)%TW+TW; sy=(cam_y-CAM_Y0)*f*BASE_K
        M = np.array([[z,0,(W/2)-z*(W/2+sx)],[0,z,(H/2)-z*(H/2+sy)]],np.float32)
        wp = cv2.warpAffine(arr,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
        bg = wp[...,:3]+bg*(1-wp[...,3:4]/255.0)
    gy = lambda wy: H/2+(wy-cam_y)*k
    y0 = max(int(gy(-196)),0); yy = np.arange(H)[:,None]; t = np.clip((yy-y0)/max(H-y0,1),0,1)
    grass = np.array([108,172,104],np.float32)*(1-t[...,None])+np.array([70,130,80],np.float32)*t[...,None]
    bg = np.where((yy>=y0)[...,None],np.broadcast_to(grass,(H,W,3)),bg)
    pa,pb = int(gy(-34)),int(gy(190))
    if pb>pa:
        r0,r1 = max(pa,0),min(pb,H); bg[r0:r1] = np.array([206,200,194],np.float32)
        for wx in np.arange(math.floor((cam_x-W/k)/260)*260, cam_x+W/k, 260):
            sx = int(W/2+(wx-cam_x)*k); cv2.line(bg,(sx,r0),(sx,r1),(176,170,165),2,cv2.LINE_AA)
        cv2.line(bg,(0,r0),(W,r0),(150,146,140),3,cv2.LINE_AA); cv2.line(bg,(0,r1),(W,r1),(150,146,140),3,cv2.LINE_AA)
    return bg, gy

def shadow(bg, gy, x_screen, k):
    sh = np.zeros((H,W),np.float32); cv2.ellipse(sh,(int(x_screen),int(gy(0)+6*k)),(int(150*k),int(18*k)),0,0,360,1.0,-1,cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh,(0,0),12*k); return bg*(1-0.32*sh[...,None])

_vig = None
def finish(img, frame_no):
    global _vig
    if _vig is None:
        yy,xx = np.mgrid[0:H,0:W]; r = np.sqrt(((xx-W/2)/(W*0.62))**2+((yy-H/2)/(H*0.66))**2)
        _vig = np.clip(1-0.38*np.clip(r-0.45,0,1)**1.4,0,1)[...,None].astype(np.float32)
    img = img*_vig*np.array([1.03,1.0,0.96],np.float32)
    img = img+np.random.default_rng(frame_no).normal(0,2.2,img.shape[:2])[...,None]
    return np.clip(img,0,255).astype(np.uint8)
