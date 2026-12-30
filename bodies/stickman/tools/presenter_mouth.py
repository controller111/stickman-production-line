"""One shot with the presenter's mouth driven by his own words on the narration track."""
import json, os, subprocess, sys
import numpy as np, cv2
from PIL import Image
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,'..'))
import girl_feature as GF, girl_blink as GB, presenter_clip as PC
from girl_clip import mouth_shape
FF='/opt/instinct/media/bin/ffmpeg'; V6='/workspace/stickman-production-line/bodies/stickman/out/qanaa/qanaa_film_v6_voice.mp4'
W,H=1280,720
spec={r['shot']:r for r in json.load(open('/downloads/qanaa_shot_spec.json'))}
shot=int(sys.argv[1]); out=sys.argv[2]
row=spec[shot]; dur=row['dur']; t_in=row['t_in']; fps=24; n=int(round(dur*fps))
ref,cln=GF.load_plate('%02d'%row['plate'])
wf=PC.white_face(ref); blobs,lab,box=PC.marks(ref,wf)
blobs.sort(key=lambda b:b['cy'])
fw=box[2]-box[0]; fh=box[3]-box[1]
best=None
for i in range(len(blobs)):
    for j in range(i+1,len(blobs)):
        p1,p2=blobs[i],blobs[j]
        if abs(p1['cy']-p2['cy'])>0.06*fh: continue
        if min(p1['area'],p2['area'])<0.45*max(p1['area'],p2['area']): continue
        sep=abs(p1['cx']-p2['cx'])
        if not (0.18*fw<=sep<=0.62*fw): continue
        if max(p1['h']/p1['w'],p2['h']/p2['w'])>3.0: continue
        sc=(p1['cy']+p2['cy'])/2.0
        if best is None or sc>best[0]: best=(sc,p1,p2)
e1,e2=best[1],best[2]
eye_cy=(e1['cy']+e2['cy'])/2.0; eye_cx=(e1['cx']+e2['cx'])/2.0
below=[b for b in blobs if b['cy']>eye_cy+0.08*fh and abs(b['cx']-eye_cx)<0.35*fw]
mouth=max(below,key=lambda b:b['area'])
tone=tuple(int(v) for v in np.median(ref[wf],0))
mcol=tuple(int(v) for v in np.median(ref[lab==mouth['i']],0))
print('shot %d p%02d  mouth %d,%d %dx%d'%(shot,row['plate'],mouth['x'],mouth['y'],mouth['w'],mouth['h']))
env,ms=PC.envelope(t_in,dur); env=env/(np.percentile(env,92)+1e-6); env=np.clip(env,0,1)
gate=np.where(env<0.18,0.0,env)
base=GB.soft_fill(ref.copy(),lab,mouth,tone)
h,w=ref.shape[:2]
small=cv2.resize(ref.astype(np.float32).mean(2),(32,18),interpolation=cv2.INTER_AREA)
iy,ix=np.unravel_index(int(np.argmax(small)),small.shape)
lp=(float(ix+0.5)*w/32.0,float(iy+0.5)*h/18.0)
yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
fall=np.exp(-(((xx-lp[0])**2+(yy-lp[1])**2)/(2.0*(0.75*w)**2)))[...,None]
p=subprocess.Popen([FF,'-y','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(W,H),'-r',str(fps),'-i','-',
    '-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',out],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
for i in range(n):
    t=i/fps; u=t/dur
    lvl=float(gate[min(len(gate)-1,int(t*1000/ms))])
    img=ref.copy() if lvl<=0.01 else base.copy()
    if lvl>0.01:
        mh=int(round(mouth['h']*(1.0+0.25*lvl))); mw=int(round(mouth['w']*(1.0+0.05*lvl)))
        my=int(round(mouth['cy']-mh/2)); mx=int(round(mouth['cx']-mw/2))
        jaw=mouth['y']+int(round(mouth['h']*1.35))
        if my+mh>jaw: mh=jaw-my
        img=GB.put(img,mouth_shape(mw,mh),(mx,my,mx+mw,my+mh),mcol,feather=0)
    dx=4.0*np.sin(2*np.pi*0.33*t); dy=2.4*np.sin(2*np.pi*0.47*t+1.1)
    gw=np.exp(-(((xx-eye_cx)**2+(yy-eye_cy)**2)/(2.0*520.0**2))).astype(np.float32)
    img=cv2.remap(img.astype(np.float32),(xx-dx*gw).astype(np.float32),(yy-dy*gw).astype(np.float32),
                  interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    g=1.0+row['swing']*(0.75*np.sin(2*np.pi*0.55*t+shot)+0.35*np.sin(2*np.pi*1.7*t+0.7))
    img=img*(1.0+(g-1.0)*fall)
    z=1.0+0.06*u; cw,ch=w/z,h/z; x0=(w-cw)/2; y0=(h-ch)/2
    fr=np.asarray(Image.fromarray(np.clip(img,0,255).astype(np.uint8)).resize((W,H),Image.BILINEAR,box=(x0,y0,x0+cw,y0+ch)),np.uint8)
    p.stdin.write(fr.tobytes())
p.stdin.close(); p.stderr.read(); p.wait()
print('wrote',out,os.path.getsize(out))
