#!/usr/bin/env python3
"""Build /downloads/heads_layers.png: every head layer alone, then the composed girl and boy.

python tools/qanaa_heads_sheet.py
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
GIRLDIR = os.path.join(REPO, 'heads', 'square', 'girl')
import qanaa_heads as Q
from PIL import Image, ImageDraw, ImageFont
F='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
f_t=ImageFont.truetype(F,36); f_l=ImageFont.truetype(F,19); f_s=ImageFont.truetype(F,18); f_x=ImageFont.truetype(F,15)

def L(v): return Q.base_layer(v)
def row_front_girl():
    return [('base (skull + nose)', Q.base_layer('front')), ('+ hair/long', Q.hair_layer('long','front')),
            ('+ ears', Q.ears_layer('front')), ('+ eyes/girl', Q.eyes_layer('girl','front')),
            ('+ mouth/neutral', Q.mouth_layer('neutral','front'))]
def row_front_boy():
    return [('base', Q.base_layer('front')), ('+ hair/short', Q.hair_layer('short','front')),
            ('+ ears', Q.ears_layer('front')), ('+ eyes/boy', Q.eyes_layer('boy','front')),
            ('+ brows/thick', Q.brows_layer('front','thick')), ('+ mouth/neutral', Q.mouth_layer('neutral','front'))]
def row_side_girl():
    return [('base', Q.base_layer('side')), ('+ hair/long', Q.hair_layer('long','side')),
            ('+ ears', Q.ears_layer('side')), ('+ eyes/girl', Q.eyes_layer('girl','side')),
            ('+ mouth/neutral', Q.mouth_layer('neutral','side'))]
def row_side_boy():
    return [('base', Q.base_layer('side')), ('+ hair/short', Q.hair_layer('short','side')),
            ('+ ears', Q.ears_layer('side')), ('+ eyes/boy', Q.eyes_layer('boy','side')),
            ('+ brows/thick', Q.brows_layer('side','thick')), ('+ mouth/neutral', Q.mouth_layer('side','side') if False else Q.mouth_layer('neutral','side'))]
def row_back():
    return [('base', Q.base_layer('back')), ('+ hair/long', Q.hair_layer('long','back')),
            ('+ ears', Q.ears_layer('back'))]

girl_f=Q.compose([i for _,i in row_front_girl()])
boy_f=Q.compose([i for _,i in row_front_boy()])
girl_s=Q.compose([i for _,i in row_side_girl()])
boy_s=Q.compose([i for _,i in row_side_boy()])
back=Q.compose([i for _,i in row_back()])
girl_brows=Q.compose([Q.base_layer('front'),Q.hair_layer('long','front'),Q.ears_layer('front'),
                      Q.eyes_layer('girl','front'),Q.brows_layer('front','thin'),Q.mouth_layer('neutral','front')])

TW,TH=250,300
rows=[('GIRL — front: every layer alone, then composed', row_front_girl(), girl_f, '= GIRL'),
      ('BOY — front: same skull, different layers', row_front_boy(), boy_f, '= BOY'),
      ('GIRL — side', row_side_girl(), girl_s, '= GIRL'),
      ('BOY — side', row_side_boy(), boy_s, '= BOY'),
      ('back (no eyes / brows / mouth on the back)', row_back(), back, '= back')]
ncol=max(len(r[1]) for r in rows)+1
W=24+ncol*(TW+14)+24
HDR=52; TITLE=96
EH=250
H=TITLE+len(rows)*(HDR+TH+14)+EH+70
sh=Image.new('RGBA',(W,H),(249,247,243,255)); d=ImageDraw.Draw(sh)
d.text((30,26),'qanaa — one skull, layered', font=f_t, fill=(28,24,20))
d.text((30,68),'heads/square/  ·  every layer of a view shares one canvas  ·  a character = layers composited', font=f_x, fill=(96,90,84))
y=TITLE
def tile(im,x,y,cap,final=False):
    box=Image.new('RGBA',(TW,TH),(255,255,255,255) if not final else (232,244,232,255))
    dd=ImageDraw.Draw(box)
    dd.rectangle([0,0,TW-1,TH-1],outline=(205,200,194,255) if not final else (60,140,80,255),width=2)
    s=min((TW-18)/im.width,(TH-52)/im.height)
    r=im.resize((max(1,int(im.width*s)),max(1,int(im.height*s))),Image.LANCZOS)
    box.alpha_composite(r,((TW-r.width)//2,8+(TH-52-r.height)//2))
    dd.text((9,TH-30),cap,font=f_x,fill=(40,36,32))
    sh.alpha_composite(box,(x,y))
for label,items,final,cap in rows:
    d.text((30,y+10),label,font=f_s,fill=(60,56,50))
    x=24
    for nm,im in items:
        tile(im,x,y+HDR-16,nm); x+=TW+14
    tile(final,x,y+HDR-16,cap,final=True)
    y+=HDR+TH+14
# expressions
d.text((30,y+8),'GIRL — ten expressions, same preset, mouth (and eyes) swapped',font=f_s,fill=(60,56,50))
tags=['00_neutral','01_happy','02_surprised','03_sad','04_angry','05_silly','06_laughing','07_sleepy','08_crying','09_worried']
EW=(W-48-9*8)//10
x=24
for t in tags:
    im=Image.open(os.path.join(GIRLDIR, t + '.png'))
    box=Image.new('RGBA',(EW,EH-40),(255,255,255,255)); dd=ImageDraw.Draw(box)
    dd.rectangle([0,0,EW-1,EH-41],outline=(205,200,194,255),width=1)
    s=min((EW-10)/im.width,(EH-40-34)/im.height)
    r=im.resize((max(1,int(im.width*s)),max(1,int(im.height*s))),Image.LANCZOS)
    box.alpha_composite(r,((EW-r.width)//2,6))
    dd.text((7,EH-40-26),t,font=f_x,fill=(40,36,32))
    sh.alpha_composite(box,(x,y+36)); x+=EW+8
y+=EH+56
# brows demo
d.text((30,y),'brows are a plain layer, not gendered — thick and thin, and the girl wearing thin (off by default: her sheet has none)',font=f_x,fill=(60,56,50))
bw=Image.new('RGBA',(W,TH+20),(249,247,243,255))
for i,(im,cap) in enumerate([(Q.brows_layer('front','thick'),'brows/thick'),(Q.brows_layer('front','thin'),'brows/thin'),(girl_brows,'girl + brows/thin')]):
    box=Image.new('RGBA',(TW,TH),(255,255,255,255)); dd=ImageDraw.Draw(box)
    dd.rectangle([0,0,TW-1,TH-1],outline=(205,200,194,255),width=1)
    s=min((TW-18)/im.width,(TH-52)/im.height)
    r=im.resize((max(1,int(im.width*s)),max(1,int(im.height*s))),Image.LANCZOS)
    box.alpha_composite(r,((TW-r.width)//2,8+(TH-52-r.height)//2))
    dd.text((9,TH-30),cap,font=f_x,fill=(40,36,32))
    sh.alpha_composite(box,(24+i*(TW+14),y+24))
sh.convert('RGB').save('/downloads/heads_layers.png')
print(sh.size)
