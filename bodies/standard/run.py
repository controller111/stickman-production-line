#!/usr/bin/env python3
"""ONE command, from the repo root:   python master_body/run.py
  [1/3] draw the pieces from characters/master-body/spec.md   [2/3] assemble the body   [3/3] render the walk video
Needs: pip install -r master_body/requirements.txt   (ffmpeg is optional; without it OpenCV writes the mp4)."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from masterbody import spec as specmod, kit, walk

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spec', help='path to spec.md (default: characters/master-body/spec.md found from here or the working dir)')
    ap.add_argument('--out', default='out/master_walk.mp4')
    ap.add_argument('--seconds', type=float, default=8.0)
    ap.add_argument('--head', help='head PNG with alpha + .json {"neck":[x,y]} (default: the shipped side head)')
    ap.add_argument('--pieces-dir', help='also write every piece as a PNG here')
    ap.add_argument('--templates-dir', help='also write the clothes silhouette template sheet here')
    ap.add_argument('--contact', help='write a contact sheet PNG of 6 frames instead of the video')
    a = ap.parse_args()
    t0 = time.time()
    print('[1/3] drawing pieces from the spec'); S = specmod.load(a.spec)
    print('      spec:', S['source']); print('      dot-to-dot lengths (fraction of H):', {k: round(v, 4) for k, v in S['lengths'].items()})
    K = kit.build(S, walk.HP)
    if a.pieces_dir:
        from PIL import Image; os.makedirs(a.pieces_dir, exist_ok=True)
        for n, (img, org) in K.items(): Image.fromarray(img).save(os.path.join(a.pieces_dir, n + '.png'))
        print('      pieces written to', a.pieces_dir)
    if a.templates_dir:
        from PIL import Image; import json; os.makedirs(a.templates_dir, exist_ok=True)
        sheet, pos = kit.template_sheet(S); Image.fromarray(sheet).save(os.path.join(a.templates_dir, 'templates_side.png'))
        json.dump(pos, open(os.path.join(a.templates_dir, 'templates_side.json'), 'w'), indent=1); print('      templates written to', a.templates_dir)
    print('[2/3] assembling the body'); body = walk.Body(S, K, a.head)
    print('      stride per walk cycle: %.1f world units' % body.cycle_dist)
    print('[3/3] rendering'); N, gen = walk.render_frames(body, S, a.seconds)
    if a.contact: walk.contact(gen, [int(N * f) for f in (0.06, 0.18, 0.32, 0.58, 0.70, 0.88)], a.contact); print('      contact sheet:', a.contact)
    else: walk.write_video(a.out, N, gen); print('      video:', a.out)
    print('total %.0fs' % (time.time() - t0))

if __name__ == '__main__': main()
