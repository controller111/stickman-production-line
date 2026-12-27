import sys, json
sys.path.insert(0,"/workspace/film")
import numpy as np
from PIL import Image
import f1_body as B

T=json.load(open("/workspace/film/timing1n.json"))
def frame(t, setname, cam, view, x, h, y, scale=None):
    bg=B.get_plate(setname).copy()
    if scale: B.paste_prop(bg,"scale",scale[0],scale[1],scale[2])
    frame=bg.crop((cam,0,cam+B.FW,B.FH)).convert("RGB")
    canvas=np.zeros((B.FH,B.FW,4),np.float32)
    if view=="side":
        B.draw_side(canvas,B._side,x,h,0,h,(t*1.85)%1.0) if False else None
    arr=np.asarray(frame,np.float32)
    return bg, frame

# simpler: reuse render path by monkeypatching SHOTS
variants=[
 ("A", dict(t=(0,1), set="corner", cam=(120,60), view="front", walk=False, x=(700,700), h=820, y=1660, scale=True), (300,1900,760)),
 ("B", dict(t=(0,1), set="corner", cam=(120,60), view="front", walk=False, x=(470,470), h=820, y=1660, scale=True), (860,1900,700)),
 ("C", dict(t=(0,1), set="corner", cam=(120,60), view="front", walk=False, x=(640,640), h=780, y=1660, scale=True), (900,1900,600)),
 ("D", dict(t=(0,1), set="corner", cam=(120,60), view="front", walk=False, x=(760,760), h=840, y=1670, scale=True), (240,1900,700)),
]
ims=[]
for name,shot,sc in variants:
    B.SHOTS=[shot]
    B.render_one = None
    # inline render of a single frame at t=20 using render() internals is heavy; use frame-level copy
    import types
    bg=B.get_plate(shot["set"]).copy()
    B.paste_prop(bg,"scale",sc[0],sc[1],sc[2])
    cx=shot["cam"][0]
    fr=bg.crop((cx,0,cx+B.FW,B.FH)).convert("RGB")
    canvas=np.zeros((B.FH,B.FW,4),np.float32)
    B.front_body.draw(canvas,(shot["x"][0],shot["y"]),shot["h"]/B.walk.WORLD_H,20.0)
    a=canvas[...,3:4]/255.0
    arr=np.asarray(fr,np.float32)
    out=Image.fromarray(np.clip(canvas[...,:3]*a+arr*(1-a),0,255).astype(np.uint8)).resize((360,640))
    ims.append(out)
m=Image.new("RGB",(360*4,640))
for i,im in enumerate(ims): m.paste(im,(360*i,0))
m.save("/workspace/film/art/chk/place.png"); print("ok")
