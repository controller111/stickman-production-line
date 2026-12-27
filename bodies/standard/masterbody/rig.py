"""Forward kinematics + drawing. Pieces live in memory (numpy), nothing is read from disk."""
import numpy as np, cv2, math

class Piece:
    def __init__(s, name, rgba, origin_px, scale, local_pivot, parent=None, local_attach=None, hp=1200, z=0, shade=1.0):
        s.name=name; s.scale=scale; s.z=z; s.parent=parent; s.hp=hp
        im=rgba
        if scale!=1: im=cv2.resize(rgba.astype(np.float32)*np.dstack([rgba[...,3:4]/255.0]*3+[np.ones(rgba.shape[:2]+(1,))]),(max(1,round(rgba.shape[1]*scale)),max(1,round(rgba.shape[0]*scale))),interpolation=cv2.INTER_AREA)
        else: im=rgba.astype(np.float32)*np.dstack([rgba[...,3:4]/255.0]*3+[np.ones(rgba.shape[:2]+(1,))])
        im[...,:3]*=shade; s.img=im.astype(np.float32)               # premultiplied
        s.rawpivot=(origin_px[0]+local_pivot[0]*hp, origin_px[1]+local_pivot[1]*hp)
        s.pivot=(s.rawpivot[0]*scale, s.rawpivot[1]*scale)
        s.rawattach=None
        if parent is not None: s.rawattach=(parent.origin[0]+local_attach[0]*parent.hp, parent.origin[1]+local_attach[1]*parent.hp)
        s.origin=origin_px

def rot(angle_deg):
    th=math.radians(angle_deg); c,sn=math.cos(th),math.sin(th)
    return np.array([[c,sn],[-sn,c]],dtype=np.float32)          # + angle = counter-clockwise on screen (y down)

def world_transforms(pieces, pose, root_pos):
    out={}
    for p in pieces:                                           # parents first
        ang=pose.get(p.name,0.0)
        if p.parent is None: piv=np.array(root_pos,np.float32); tot=ang
        else:
            Rp,pivp,totp=out[p.parent.name]
            rel=np.array([(p.rawattach[0]-p.parent.rawpivot[0])*p.parent.scale,(p.rawattach[1]-p.parent.rawpivot[1])*p.parent.scale],np.float32)
            piv=pivp+Rp@rel; tot=totp+ang
        out[p.name]=(rot(tot),piv,tot)
    return out

def draw(canvas, p, R, piv, k=1.0, img=None, pivot=None):
    img=p.img if img is None else img; pivot=p.pivot if pivot is None else pivot
    h,w=img.shape[:2]
    M=np.zeros((2,3),np.float32); M[:,:2]=R*k; M[:,2]=piv-(R*k)@np.array(pivot,np.float32)
    corners=np.array([[0,0],[w,0],[w,h],[0,h]],np.float32); wc=(M[:,:2]@corners.T).T+M[:,2]
    x0=int(math.floor(wc[:,0].min()))-1; y0=int(math.floor(wc[:,1].min()))-1; x1=int(math.ceil(wc[:,0].max()))+1; y1=int(math.ceil(wc[:,1].max()))+1
    H,W=canvas.shape[:2]; cx0,cy0,cx1,cy1=max(x0,0),max(y0,0),min(x1,W),min(y1,H)
    if cx1<=cx0 or cy1<=cy0: return
    M2=M.copy(); M2[:,2]-=np.array([cx0,cy0],np.float32)
    wp=np.clip(cv2.warpAffine(img,M2,(cx1-cx0,cy1-cy0),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)),0,255)
    roi=canvas[cy0:cy1,cx0:cx1]; roi[:]=wp+roi*(1-wp[...,3:4]/255.0)
