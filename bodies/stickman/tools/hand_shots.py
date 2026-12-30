"""Two shots where a hand has to stay put or move on its own."""
import json,os,subprocess,sys
import numpy as np, cv2
from PIL import Image
FF='/opt/instinct/media/bin/ffmpeg'
def render(plate,out,dur,pins,move=None,zoom=0.06,fps=24):
    ref=np.asarray(Image.open('/workspace/stickman-production-line/films/qanaa/plates/reference/%02d.webp'%plate).convert('RGB')).astype(np.float32)
    h,w=ref.shape[:2]
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    small=cv2.resize(ref.mean(2),(32,18),interpolation=cv2.INTER_AREA)
    iy,ix=np.unravel_index(int(np.argmax(small)),small.shape)
    lp=(float(ix+0.5)*w/32.0,float(iy+0.5)*h/18.0)
    fall=np.exp(-(((xx-lp[0])**2+(yy-lp[1])**2)/(2.0*(0.75*w)**2)))[...,None]
    cx,cy=pins[0]
    gw=np.exp(-(((xx-cx)**2+(yy-cy)**2)/(2.0*520.0**2))).astype(np.float32)
    for (px,py,sigma) in pins[1:]:
        gw=gw*(1.0-np.exp(-(((xx-px)**2+(yy-py)**2)/(2.0*sigma*sigma))).astype(np.float32))
    n=int(dur*fps)
    p=subprocess.Popen([FF,'-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r',str(fps),'-i','-',
        '-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',out],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    for i in range(n):
        t=i/fps; u=t/dur
        dx=4.0*np.sin(2*np.pi*0.33*t); dy=2.4*np.sin(2*np.pi*0.47*t+1.1)
        mx=(xx-dx*gw).astype(np.float32); my=(yy-dy*gw).astype(np.float32)
        if move:
            hx,hy,hs,amp=move
            hw=np.exp(-(((xx-hx)**2+(yy-hy)**2)/(2.0*hs*hs))).astype(np.float32)
            mx=(mx+amp*np.sin(2*np.pi*0.8*t)*hw).astype(np.float32)
            my=(my+amp*0.6*np.sin(2*np.pi*0.8*t+0.6)*hw).astype(np.float32)
        img=cv2.remap(ref,mx,my,interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        g=1.0+0.045*(0.75*np.sin(2*np.pi*0.55*t+plate)+0.35*np.sin(2*np.pi*1.7*t+0.7))
        img=img*(1.0+(g-1.0)*fall)
        z=1.0+zoom*u; cw,ch=w/z,h/z
        fr=np.asarray(Image.fromarray(np.clip(img,0,255).astype(np.uint8)).resize((1280,720),Image.BILINEAR,
            box=((w-cw)/2,(h-ch)/2,(w-cw)/2+cw,(h-ch)/2+ch)),np.uint8)
        p.stdin.write(fr.tobytes())
    p.stdin.close(); p.stderr.read(); p.wait()
    print('wrote',out,os.path.getsize(out))
# plate 5: her hand on the light switch at ~456,376; the body breathes, the hand stays
render(5,'/tmp/hand_p5.mp4',5.0,[(568,286),(456,376,95)])
# plate 20: both hands on the handle; they move a little on it
render(20,'/tmp/hand_p20.mp4',4.2,[(982,554)],move=(1100,700,260,3.0),zoom=0.05)
