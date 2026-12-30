"""A seated pose placed by hand on the rig's own joints, with the sheet's head mounted."""
import json,sys,os,math
import numpy as np, cv2
sys.path.insert(0,'.'); sys.path.insert(0,'..')
import qanaa_20s as Q, girl_mount as GM
from stickman import pose, solve, head as headlib
H=1.0
def build(view='front', hip_h=0.085, knee_out=0.19, knee_up=0.075, ankle_in=0.055, ankle_fwd=0.10, arm='lap'):
    P=np.array([0.0,hip_h])
    O={'view':view,'pelvis':P,'neck':P+np.array([0.0,pose.NECK_UP]),'torso':0.0,'head':0.0}
    sh=P+np.array([0.0,0.268])
    for tag,s in (('a','r'),('b','l')):
        sg = 1.0 if s=='r' else -1.0
        O['shoulder_'+tag]=sh+np.array([0.075*sg,0.0])
        O['hip_'+tag]=P+np.array([0.045*sg,0.0])
        if view=='front':
            O['knee_'+tag]=P+np.array([knee_out*sg,knee_up])
            O['ankle_'+tag]=P+np.array([ankle_in*sg,-hip_h+0.012])
            O['foot_'+tag]=(-25.0*sg)
            O['depth_'+tag]=0.5*sg
        else:
            O['knee_'+tag]=P+np.array([knee_out*0.9, knee_up])
            O['ankle_'+tag]=P+np.array([ankle_fwd+0.02*abs(sg), -hip_h+0.02])
            O['foot_'+tag]=-8.0
            O['depth_'+tag]=0.5 if s=='r' else -0.5
        O['sign_'+tag]=sg
        # arms resting on the knees
        O['elbow_'+tag]=O['shoulder_'+tag]+np.array([0.10*sg,-0.10])
        O['wrist_'+tag]=O['knee_'+tag]+np.array([-0.01*sg,0.045])
        O['hand_'+tag]=-60.0
    return O
if __name__=='__main__':
    Q.SS=1; Q.OW,Q.OH=900,900; Q.HPX=760.0
    Q.PYJ=json.load(open('../characters/slim/outfits_pyjama_v2.json')); Q.PYJ['puffy']=True
    tiles=[]
    for view,row in (('front',1),('side',5)):
        art,off,k=GM.mount(row,1)
        GM.install(view,art,off,headlib)
        O=build(view)
        img,al=Q.render_rgba(O,'closed',tint=True)
        ys,xs=np.nonzero(al)
        c=img[ys.min():ys.max()+1,xs.min():xs.max()+1]; a2=al[ys.min():ys.max()+1,xs.min():xs.max()+1]
        bg=np.full((c.shape[0],c.shape[1],3),238,np.uint8)
        m=(a2[...,None].astype(np.float32)/255.0)
        t=(c*m+bg*(1-m)).astype(np.uint8)
        h=560; w=int(t.shape[1]*h/t.shape[0])
        t=cv2.resize(t,(w,h),interpolation=cv2.INTER_AREA)
        cv2.putText(t,view,(6,24),cv2.FONT_HERSHEY_SIMPLEX,0.7,(20,20,20),2)
        tiles.append(t)
        headlib._c.clear()
    W=sum(t.shape[1] for t in tiles)+20; Hh=max(t.shape[0] for t in tiles)
    out=np.full((Hh,W,3),238,np.uint8); x=0
    for t in tiles: out[:t.shape[0],x:x+t.shape[1]]=t; x+=t.shape[1]+20
    cv2.imwrite('/downloads/girl_sit_pose.png',cv2.cvtColor(out,cv2.COLOR_RGB2BGR))
    print('wrote',out.shape)
