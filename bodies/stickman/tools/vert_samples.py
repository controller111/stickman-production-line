import json, os, subprocess, sys
import numpy as np, cv2
from PIL import Image
sys.path.insert(0,'.'); sys.path.insert(0,'..')
import girl_feature as GF
FF='/opt/instinct/media/bin/ffmpeg'
ref,_=GF.load_plate('04')
h,w=ref.shape[:2]
dur=8.0; fps=24; n=int(dur*fps)
small=cv2.resize(ref.astype(np.float32).mean(2),(32,18),interpolation=cv2.INTER_AREA)
iy,ix=np.unravel_index(int(np.argmax(small)),small.shape)
lp=(float(ix+0.5)*w/32.0,float(iy+0.5)*h/18.0)
yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
fall=np.exp(-(((xx-lp[0])**2+(yy-lp[1])**2)/(2.0*(0.75*w)**2)))[...,None]
gw=np.exp(-(((xx-w*0.5)**2+(yy-h*0.5)**2)/(2.0*520.0**2))).astype(np.float32)
# A: 9:16 window at full plate height, centred on the shot centre (0.5, 0.5)
cw=int(round(h*9/16)); ch=h
x0=int(round(w*0.5-cw/2)); y0=0
print('A window %dx%d at %d,%d  scale %.4f  width kept %.1f%%'%(cw,ch,x0,y0,1080/cw,100*cw/w))
def run(out,mode):
    p=subprocess.Popen([FF,'-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1920','-r',str(fps),'-i','-',
                        '-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',out],
                       stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    for i in range(n):
        t=i/fps
        img=ref.copy()
        dx=4.0*np.sin(2*np.pi*0.33*t); dy=2.4*np.sin(2*np.pi*0.47*t+1.1)
        img=cv2.remap(img.astype(np.float32),(xx-dx*gw).astype(np.float32),(yy-dy*gw).astype(np.float32),
                      interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        g=1.0+0.045*(0.75*np.sin(2*np.pi*0.55*t+4)+0.35*np.sin(2*np.pi*1.7*t+0.7))
        img=img*(1.0+(g-1.0)*fall)
        im=Image.fromarray(np.clip(img,0,255).astype(np.uint8))
        if mode=='crop':
            c=im.crop((x0,y0,x0+cw,y0+ch)).resize((1080,1920),Image.LANCZOS)
        else:
            bg=im.resize((540,304),Image.LANCZOS).resize((1080,1920),Image.LANCZOS)
            bg=np.asarray(bg,np.float32)*0.45
            bg=cv2.GaussianBlur(bg,(0,0),18)
            ph=int(round(1080*9/16)); py=(1920-ph)//2
            fg=np.asarray(im.resize((1080,ph),Image.LANCZOS),np.float32)
            bg[py:py+ph,:,:]=fg
            c=Image.fromarray(np.clip(bg,0,255).astype(np.uint8))
        p.stdin.write(np.asarray(c,np.uint8).tobytes())
    p.stdin.close(); err=p.stderr.read().decode()[-200:]; p.wait()
    print('wrote',out,os.path.getsize(out),'bytes', 'ERR' if p.returncode else '')
    if mode!='crop': print('B picture height %d px, bars %d px each'%(ph,py))
run('/tmp/vertA.mp4','crop'); run('/tmp/vertB.mp4','letterbox')
