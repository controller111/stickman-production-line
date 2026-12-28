#!/usr/bin/env python3
"""quick 5s test of a motion file on the slim body: python tools/qanaa_motion_test.py sit_floor sleep_side"""
import os, sys, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qanaa_20s as Q

OUT = os.path.join(Q.ROOT, 'out', 'qanaa')
FPS = 24


XAT = {'sit_floor': 700, 'sleep_side': 950}


def run(name, frames=120):
    mot = Q.motion.load(name)
    per = mot['period_s']
    bg = Q.cover(Q.BG)
    path = os.path.join(OUT, 'test_%s.mp4' % name)
    p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', '%dx%d' % (Q.OW, Q.OH), '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    still = None
    for i in range(frames):
        t = i / FPS
        O = Q.pose.at(mot, 'side', (t % per) / per)
        img, a = Q.render_rgba(O, tint=True)
        fr = bg.copy(); Q.stamp(fr, img, a, XAT.get(name, Q.X0), Q.GROUND)
        p.stdin.write(cv2.resize(fr, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)[:, :, ::-1].tobytes())
        if i == frames // 2:
            still = os.path.join(OUT, 'test_%s.png' % name)
            cv2.imwrite(still, cv2.resize(fr, (Q.OW, Q.OH), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    p.stdin.close(); p.wait()
    print('wrote', path, still)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        run(n)
