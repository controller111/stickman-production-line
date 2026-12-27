#!/usr/bin/env python3
"""Front-view master body: assembled from rig-v03's generated front pieces + the engine's own
heads/neck system, so a character facing the camera is a real front body."""
import json, math, os, sys
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, "/downloads/phase10/master_body")
from masterbody import rig, heads, neck, walk, kit, spec as specmod

FRONT = "/downloads/phase10/characters/master-body/master/front"
HP = walk.HP


def load_piece(name):
    im = np.array(Image.open(os.path.join(FRONT, name + ".png")).convert("RGBA"))
    return im


class FrontBody:
    """same rig.Piece machinery as walk.Body, driven by the front pieces' own anchors"""

    def __init__(self, head_path=None, spec_path="/downloads/phase10/characters/master-body/spec.md"):
        K = kit.build(specmod.load(spec_path), HP)
        A = json.load(open(os.path.join(FRONT, "anchors.json")))
        J = A["_joints"]
        self.SC = walk.WORLD_H / HP
        torso_img = load_piece("torso")
        neck_y = J["shoulder_L"][1] - 0.036        # neck joint sits above the shoulders
        t_img, t_org = neck.add_neck(torso_img, tuple(A["torso"]), neck_y, HP)
        P = {}
        self.P = P
        sc = self.SC

        def add(name, key, origin, parent=None, attach=None, z=0, shade=1.0):
            P[name] = rig.Piece(name, load_piece(key) if isinstance(key, str) else key, origin,
                                sc, (0, 0), P[parent] if parent else None, attach, HP, z, shade)

        P["torso"] = rig.Piece("torso", t_img, tuple(t_org), sc, (0, 0), None, None, HP, 5, 1.0)
        himg, anc = heads.load(head_path, HP)
        P["head"] = rig.Piece("head", himg, (0, 0), sc, (anc[0] / HP, anc[1] / HP), P["torso"],
                              (0.0, neck_y), HP, 6, 1.0)
        for side, sgn in (("L", -1), ("R", 1)):
            sh, el, wr = J["shoulder_" + side], J["elbow_" + side], J["wrist_" + side]
            hip, knee, ank = J["hip_" + side], J["knee_" + side], J["ankle_" + side]
            sh_of = 0.86 if side == "L" else 1.0
            add("upper_arm_" + side, "upper_arm", tuple(A["upper_arm"]), "torso", (sh[0], sh[1]), 11, sh_of)
            add("forearm_" + side, "forearm", tuple(A["forearm"]), "upper_arm_" + side,
                (el[0] - sh[0], el[1] - sh[1]), 12, sh_of)
            himg_h, horg_h = K["hand_relaxed"]
            P["hand_" + side] = rig.Piece("hand_" + side, himg_h, horg_h, sc, (0, 0), P["forearm_" + side],
                                          (wr[0] - el[0], wr[1] - el[1]), HP, 13, sh_of)
            add("thigh_" + side, "thigh", tuple(A["thigh"]), "torso", (hip[0], hip[1]), 2 if side == "L" else 8, sh_of)
            add("shin_" + side, "shin", tuple(A["shin"]), "thigh_" + side,
                (knee[0] - hip[0], knee[1] - hip[1]), 2.2 if side == "L" else 8.2, sh_of)
            add("foot_" + side, "foot", tuple(A["foot"]), "shin_" + side,
                (ank[0] - knee[0], ank[1] - knee[1]), 2.1 if side == "L" else 8.1, sh_of)
        order = ["torso", "head"]
        for side in ("L", "R"):
            order += [n + "_" + side for n in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot")]
        self.list = [P[n] for n in order]

    def draw(self, canvas, root, k, t=0.0):
        """standing front pose with a small idle: breath, weight shift, arm sway"""
        br = math.sin(2 * math.pi * t / 4.2)          # one breath every 4.2 s
        sh = math.sin(2 * math.pi * t / 9.0)          # slow weight shift
        pose = {"torso": 0.7 * sh, "head": -0.9 * sh + 0.5 * br}
        for side, sgn in (("L", 1), ("R", -1)):
            pose["upper_arm_" + side] = sgn * (1.6 * sh) + 1.1 * br
            pose["forearm_" + side] = -sgn * (1.2 * sh) + 0.8 * br
            pose["hand_" + side] = sgn * 1.0 * sh
        root = (root[0] + 1.5 * sh, root[1] - 2.0 * br)
        T = rig.world_transforms(self.list, pose, root)
        for p in sorted(self.list, key=lambda q: q.z):
            R, piv, _ = T[p.name]
            rig.draw(canvas, p, R, piv, k)


if __name__ == "__main__":
    import numpy as np
    b = FrontBody("/workspace/film/heads/spiky_front.png")
    W, H = 1080, 1920
    canvas = np.zeros((H, W, 4), np.float32)
    k = 780.0 / walk.WORLD_H
    b.draw(canvas, (540, 1620), k)
    bg = np.full((H, W, 3), 236, np.float32)
    a = canvas[..., 3:4] / 255.0
    out = canvas[..., :3] * a + bg * (1 - a)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save("/workspace/film/art/chk/front_body.png")
    print("ok")
