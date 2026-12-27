# master_body: spec.md -> pieces -> body -> walk video, one command

Put this folder at the repo root (next to `characters/`). Nothing else is needed: no other character, no reference images, no absolute paths.

```
pip install -r master_body/requirements.txt
python master_body/run.py
```

Result: `out/master_walk.mp4` (1920x1080, 24 fps, 8 s, about 85 s to render on one CPU).

What it does, in order (the script prints these three lines):
1. draws every piece from `characters/master-body/spec.md` (side-view leg lengths use vertical row differences; front/back lengths use the corrected x/y joint coordinates; if the file is missing the same measurements built into `masterbody/spec.py` are used)
2. assembles the body (torso, head, arms, forearms, four hand states, thighs, shins, feet) with forward kinematics
3. renders the walk, a point with the near arm, a wave with the far arm, to mp4

Options: `--seconds N`, `--out PATH`, `--spec PATH`, `--head PNG` (with a `.json` holding `{"neck":[x,y]}`), `--pieces-dir DIR` (write every piece as PNG), `--templates-dir DIR` (write the clothes silhouette sheet and its JSON), `--contact PNG` (six preview frames instead of the video, 4 s).
ffmpeg is optional: without it OpenCV writes the mp4.

Layout: `run.py` (entry) | `masterbody/spec.py` (reads spec.md) | `kit.py` (draws pieces and templates) | `rig.py` (FK, drawing) | `heads.py` | `scenebg.py` (park, camera, grade) | `walk.py` (animation, render, video) | `assets/head_default_side.*` (the one head shipped) | `docs/` (reference in Arabic).
