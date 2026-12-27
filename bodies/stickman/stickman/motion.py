"""Periodic keyframe tracks read from JSON."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load(name):
    with open(os.path.join(ROOT, 'motions', name + '.json'), encoding='utf-8') as f:
        m = json.load(f)
    if 'frames' in m:                      # keys written in frame numbers -> phase
        m['period_s'] = m['frames']/m['fps']; m.setdefault('video_s', m['period_s']*m.get('video_loops', 1))
        def walk_(node):
            if isinstance(node, dict):
                if 'keys' in node: node['keys'] = [[k[0]/m['frames']]+k[1:] for k in node['keys']]
                for v in node.values(): walk_(v)
        walk_(m)
    return m

def sample(track, p):
    K = track['keys']; p %= 1.0
    if p < K[0][0]: p += 1.0
    for i, (p0, v0, kind, *_) in enumerate(K):
        p1, v1 = (K[i+1][0], K[i+1][1]) if i+1 < len(K) else (K[0][0]+1.0, K[0][1])
        if p0 <= p <= p1:
            u = (p-p0)/(p1-p0)
            if kind == 'linear': return v0+(v1-v0)*u
            if kind == 'ballistic': return v0+(v1-v0)*u+4*K[i][3]*u*(1-u)      # free-flight parabola, 4th value = apex
            if kind == 'smooth': return v0+(v1-v0)*u*u*u*(u*(6*u-15)+10)
            if kind == 'hermite':               # matches the linear stance speed at both ends (no velocity jump)
                m = track['slope']*(p1-p0); u2, u3 = u*u, u*u*u
                return (2*u3-3*u2+1)*v0+(u3-2*u2+u)*m+(-2*u3+3*u2)*v1+(u3-u2)*m
            if kind == 'spline':                # periodic Catmull-Rom, uneven key spacing
                n = len(K)
                def key(j): return K[j % n][0]+(j//n), K[j % n][1]
                (ta, va), (tb, vb) = key(i-1), key(i+2)
                m0 = (v1-va)/(p1-ta)*(p1-p0); m1 = (vb-v0)/(tb-p0)*(p1-p0); u2, u3 = u*u, u*u*u
                return (2*u3-3*u2+1)*v0+(u3-2*u2+u)*m0+(-2*u3+3*u2)*v1+(u3-u2)*m1
            raise ValueError(kind)
    raise ValueError(p)
