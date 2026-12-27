import numpy as np, f1_stage as F
rows=[]
for s in F.SHOTS:
    for u in (0.05,0.5,0.95):
        t=s["t"][0]+(s["t"][1]-s["t"][0])*u
        im,_=F.frame_at(t)
        a=np.asarray(im.convert("RGB")).astype(np.int16)
        H,W,_=a.shape; b=int(H*0.06)
        ring=np.concatenate([a[:b].reshape(-1,3),a[-b:].reshape(-1,3),a[:,:int(W*0.04)].reshape(-1,3),a[:,-int(W*0.04):].reshape(-1,3)])
        edge_dark=float((ring.max(axis=1)<40).mean()*100)
        dark=(a.max(axis=2)<40)
        rowrun=int(dark.sum(axis=1).max()); colrun=int(dark.sum(axis=0).max())
        rows.append((edge_dark,rowrun/W*100,colrun/H*100,s["st"],round(t,1)))
print("frames:",len(rows))
print("edge near-black pct max: %.3f"%max(r[0] for r in rows))
print("max full-row dark run pct: %.1f"%max(r[1] for r in rows))
print("max full-col dark run pct: %.1f"%max(r[2] for r in rows))
for r in sorted(rows,reverse=True)[:5]: print("  edge=%.3f rowrun=%.1f%% colrun=%.1f%% %s t=%s"%r)
