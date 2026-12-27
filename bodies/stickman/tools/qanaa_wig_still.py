#!/usr/bin/env python3
"""Front and side still of the head, on a plain background and with no night tint: this is a check
of the wig itself, so the face must show its true colour.

python tools/qanaa_wig_still.py   -> out/qanaa/wig_front.png, out/qanaa/wig_side.png
"""
import os, sys, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qanaa_20s as Q
bg = np.full((Q.H * Q.SS, Q.W * Q.SS, 3), 236, np.uint8)
for view in ('front', 'side'):
    img, a = Q.render_rgba(Q.pose.standing(view), 'closed', tint=False)
    fr = bg.copy(); Q.stamp(fr, img, a, 640, 980)
    cv2.imwrite(os.path.join(Q.ROOT, 'out', 'qanaa', 'wig_%s.png' % view),
                cv2.resize(fr, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    print('wrote', view)
