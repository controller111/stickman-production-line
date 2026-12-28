# HANDOFF — the stickman production line

Read this first. It is written so a new agent can pick the line up from this file alone.

## What this is

A parametric stickman character for the channel's films, plus the pipeline that turns a script into a finished vertical film.

**This repository is a separate line.** It is not related to `faceless-video-pipeline`: different code, different history, no shared branches, no merge.

## The tree

- `bodies/stickman/` — the stickman body: `stickman/` (pose, solve, draw, head, motion, talk), `characters/slim/spec.json` (measurements), `characters/slim/outfits.json` (wardrobe, one line per outfit), `motions/` (walk, walk_slow, run, sit, jump, flight, talk, expressions, sockets, plus `audio/speech_ar.wav`), `ref/` (the sheets the spec was measured from), `tests/`, `run.py`.
- `bodies/standard/` — the standard body (phase 10): `masterbody/` (rig, kit, spec, neck, heads, scenebg), `engine/` (dress, skin, head, head_art, front_back, side, from_drawing, measure, measure_new, motion, solve, talk), `assets/master-body/` (the body pieces per view with `anchors.json`), `engine/assets/head/` (face layers per view), `docs/`, `run.py`.
- `heads/square/` — his square head: the twelve layers (front, side, back head; hair; three mouth states), the no-hair three-view sheet, and the variants `spiky/` (ten expressions, three head views, three boxes) and `old_man/`.
- `face/` — eyes and mouths as their own sheets. The square head has no separate brows to cut and a blank back; the standard body's full face system (four brows, five mouths, eyes, glasses, mask, per view) is in `bodies/standard/engine/assets/head/`.
- `scenes/` — his five drawings, the 24 plates built for film one, and `f1_stage.py` which builds the plates.
- `films/film-01` to `film-04` — the four films. Film one is built; two, three and four have scripts and voices only. Film one's working scripts are in `films/film-01/work/`.
- `tools/` — proof strips, QC, sheet builders.
- `wardrobe/` — a note; the stickman wardrobe lives with its body.

## Which body and head the current film uses

Film one, `f1_b07` «الميزان»: the **stickman body** (`bodies/stickman`) with the **square head** (`heads/square`). The engine looks for its head layers in `bodies/stickman/characters/slim/head` first and falls back to `heads/square` at the repo root, so the head can live in one place for every body.

A channel is one line: which body, which head, which clothes.

## Commands

The stickman body, from `bodies/stickman`:

```bash
pip install numpy opencv-python pillow
python run.py sheets                                   # character sheets into out/
python run.py video walk side school                   # a walk cycle, side view, school outfit
python run.py video run front hero
python run.py talk front thobe motions/audio/speech_ar.wav
python -m unittest tests/test_slim.py
```

Film one, from `films/film-01`:

```bash
python f1_film.py                 # renders the whole film, 0 to 207.24 s
python f1_film.py seg 0 30 test   # renders one segment: from, to, name
python f1_stage.py                # writes the stage contact sheet
```

**Caveat that will bite you:** `f1_film.py`, `f1_stage.py`, `film.py` and the `work/` scripts carry absolute sandbox paths (`/workspace/film/...`, `/downloads/...`). They run as they are only inside that sandbox. Before they run anywhere else, change those paths to relative ones and point them at `scenes/` for his drawings and the plates.

## What is verified

- The stickman engine builds from the repository layout: it found `heads/square` from `bodies/stickman` and drew the three views. Done in the sandbox against a copy of this tree.
- Film one is finished and checked: 207.25 s, 1080x1920, h264 + aac, -16.4 LUFS, true peak -1.6 dBTP, frame-by-frame scan clean. The master and the voice are in `films/film-01/`.
- The standard body's code and art are in the repository, but that body has **not** been run from this tree. Expect path fixes on first run.

## Known issues

- The side walk still slides the foot; the poses are the old engine's.
- His awning sheet is five loose objects on one page, not a background, and the street and corner already draw their own awnings, so it must not be pasted onto them.
- The scale's dial is blank on purpose: the needle is a separate layer he drew, and it is not in this repository yet. The dial's centre is pixel (654, 909) in `scenes/1000275546-5fd1845b-ea424a9c.jpg`, face radius 289 px.
- Captions must use a font that covers `.` `:` `«` `»` — NotoSansArabic-Bold — and no numerals: numbers are words only, from the approved script.
- The caption track must be the script's own words at the original timings; re-splitting must not recompute times proportionally, and no line may end on a single orphan word.
- Sockets are wired to the joints but have not been tested with attachments on the stickman body.
- Films two, three and four are scripts and voices only; nothing is built for them.

## qanaa — state after the 1:08 AM run (branch `qanaa-build`, commits 6d4df1a, 8d4edea, ed58728)

- The user's wig is in the repo: `bodies/stickman/films/qanaa/assets/girl_short_wig_only.svg`
  (4 paths: front, back, side, and the small one is the ear cut-out).
- `tools/qanaa_wig.py` rebuilds the head layers from the pre-wig ones (git 06eeb86) + the wig at 4x.
  Front is the approved 1:1 face-box mapping; the side is scaled off the head box (1.30) and anchored
  so the hair ends 0.60 of a face height below the chin, like the front. It writes
  `characters/slim/head/head_crop.json`, which `qanaa_20s.py` applies to `head.CROP` (the engine file
  is never edited). Mouth layers are re-pasted from the old canvas by `(-X0, -Y0)`.
- `tools/qanaa_wig_still.py` renders the two wig stills with **no night tint**.
- `tools/qanaa_first_minute.py`: the shot list now follows the narration in `films/qanaa/captions.ass`.
  Plates 03/15/16 are the TV broadcast (anchor) and are inserts with no character; the girl only goes
  on plates that draw her (04, 22), flipped so she faces the TV, with her face box landing on the
  drawn girl's face box (`FACE` table, plate px) and `HEAD_SCALE` (default 1.45).
- Environment: the workspace box needs `pip install opencv-python-headless`; `/downloads/pkg` is gone,
  the plates live at `films/qanaa/plates/` on this branch.

### Open
- `side_eyes_closed.png` (transparent 352x368) still not sent by the user; sleep pose keeps the eye open.
- The seated pose (`sit_floor`, `seated_cross_legged`) reads as a crouch from the side — needs the
  motion fixed, not the renderer.
- The engine's head/body ratio is smaller than the drawn girl's in the plates; matching her size 1:1
  pushes the feet out of frame. A design decision for the user.
- The side eye in the sheet sits high (7-31% of the face box vs 40-60% in the front), so it reads
  tucked under the fringe. Left as drawn.

### Plate 04 is the judge for the composite (user's call, Dec 28 01:32)

`films/qanaa/assets/ref04_user.png` (1280x720 copy the user sent). Measured on it, scaled to the
2048 plate space: her face box is **x 696-866, y 379-587** (170 x 208). In that plate the profile
face is almost fully visible (eye, nose, mouth, chin), the fringe sits on the forehead only, and
the hair mass is above and behind her. The white teddy bear she hugs has **no asset in the repo**.

So for the room shots: the side wig must leave that face visible (today it covers ~40% of the face
box width and the fringe sits on the eye), the character is mirrored so she faces the TV (left),
and she is sized to the plate's head with the frame re-framed (render taller and crop) instead of
shrunk. Captions: `films/qanaa/captions.ass` holds «قناة مش موجودة.» with no doubled letter; the
duplicated ش the user saw is a burn-in shaping/spacing artifact to check glyph by glyph.

### Decisions from main (Dec 28 01:33) and the next step

- Teddy bear: no layer, skip it for now; main will send one if the user agrees.
- Pose: **allowed to create a new motion file** `motions/sit_floor_v2.json` (the rule only forbids
  editing existing motion files). Target, from plate 04: cross-legged, both legs folded in front of
  her and off the ground, not a crouch on the knees.
- Captions: burn one frame and check «مش موجودة» letter by letter before the full render.
- Face: keep aligning on plate 04's eye and nose for now; the user is drawing a new head.

`motions/sit_floor.json` format: `{name, views:["side"], fps, frames, phases:{stand, sit_down_floor,
seated_cross_legged, stand_up_floor, stand_end}, side:{ik:{torso, head, hip_x, hip_height, foot_x,
foot_x_f, foot_y, foot_angle, upper_arm, forearm, upper_arm_f, forearm_f, hand}}, seat:{...},
shadow_x_H}` where every channel is `{keys: [[frame, value, interp], ...]}`. In the current file the
seated phase (frames 40-80) holds hip_height 0.048, foot_x -0.0389, foot_y 0.0253, foot_angle 165,
and that is what reads as a crouch. v2 should hold the same phase window but put the feet in front
of the hips near the floor (foot_x positive, foot_y small) and drop the knee, then be checked as a
still against plate 04 before it goes into any render.

## qanaa — the girl, engine-built (Dec 28 14:57)

The direction that stands: **she is the engine's own character.** The stick-man body and the square
base head as they are, his wig on that head, her colours and her pyjama set up as an outfit, the
engine's movement files driving her, composited on one of his clean backgrounds at the reference
position and size. Nothing is cut out of his drawings; nothing is rebuilt.

`tools/qanaa_girl_shot.py` (new, no engine file edited):
- `setup()` puts `heads/square/girl/*` where the engine reads a head, through `qanaa_girl_head_install`.
- Outfit = `characters/slim/outfits_pyjama_v2.json` + `puffy` (his pyjama is baggy).
- `ref_for(bg)` carries the plate-22 reference onto a background of any size: pelvis x 800, sole
  y 1039, H 880 on the 2048 plate; the clean plates are 2096x1184 (k = 1.0234).
- `frame()` draws her on black and on white and takes alpha = 1-(W-B)/255, so the composite has no
  colour fringe. `mirror` flips her about her own x (the engine's side view faces +x, his plate's
  girl faces -x).
- `shot()` walks her out from the reference position and back, ten seconds.
- `calib()` prints the movement-file calibration.

**The walk's calibration (measured, not assumed):** `solve.py` rescales motion lengths by
`SCALE = 1.1120` because the motion files were authored for a body with a 0.259 H leg and this body's
is 0.288. The poses fit. The *travel* constant in `run.py` was never rescaled: it walks the side view
at 0.4185 H per cycle, while the file's own planted foot travels 0.463 H per cycle
(0.4185 x 1.112 = 0.465). At the old constant the planted foot slides ~0.045 H (~40 px at her size)
every cycle. `qanaa_girl_shot.py` uses the measured stride.

**Still rough:** her limbs are the engine's slim tubes, so the pyjama reads tighter than his drawing;
the head layer carries no mouth; the hair is his wig mass, drawn as a solid shape with the head.

### After the ten-second pass (Dec 28 15:00)

- `tools/qanaa_girl_mouth.py` writes `characters/slim/head_girl/{front,side,back}_mouth_{closed,half,open}.png`
  on the head layer's own canvas, which is where `head.py` looks for a mouth. Closed at rest is a
  small dark lens in his mouth family (ink 26,20,16 / dark 54,33,26), no pink, no red; sized off her
  own face box (width 0.175 of the face, height 0.055 closed / 0.16 half / 0.30 open). Data files only.
- `tools/qanaa_stride.py` measures the stride off each motion file's planted foot and writes
  `motions/_stride.json` (a new sidecar; no existing motion file is edited). Measured:
  walk_slow 0.4463 H/cycle, run 0.6596 H/cycle. run.py's 0.4185 is 6.2% short of walk_slow and
  10.6% short of 0.4185 x solve.SCALE (0.4654); the planted foot slides ~0.03-0.045 H per cycle.
- `qanaa_girl_shot.py shot` now renders **two shots joined by a hard cut**: shot 1 walks right from
  the reference position, shot 2 walks left from where shot 1 ended. No mirror flip inside a shot
  and no drawn turn. A mirror about the canvas centre only keeps her at x if she is drawn at
  w-1-x first - that bug put her on the wrong side of the room in the first ten seconds.
- Open: her limbs are the engine's slim tubes, so the pyjama reads tighter than his baggy drawing.

### The face, and the head as layers (Dec 28 15:36)

The head is now a composition, not a character. Fixed on every video: the square base head, its ears,
the eyes and the mouth. Variable per video: the wig and the clothes.

`tools/qanaa_face.py` (new, no engine file edited):
- `head(view, hair=..., eyes=..., mouth=..., brows=...)` composes base + [hair] + ears + eyes + brows
  + mouth on the layer's own canvas. `hair` is `'wig'` (his vector, through `qanaa_heads.hair_cut_layer`),
  `'long'`, `'short'`, or `None` for the bald head.
- `install(out, hair=...)` writes one head per named state (`open`, `blink`, `blink_half`, `talk_open`,
  `talk_half`, `sad`, `laugh`, `cry`) into `<out>/<state>/<view>_head.png` + `crop.json`.
  A shot points `headlib.DIR` at a state directory and sets `headlib.CROP` from `crop.json`.
- Scale: `f = 276 / face width` of the base layer (the engine's own head layer is 276 px across the face;
  `H._face_box` takes the widest single row so the ear tabs do not count).
- `NECK_DROP` per view (front 2, side 30, back 18 layer px): the base head's neck point sits above the
  collar and left an orange column under the chin; the drop puts his chin line back on the collar.
- `blink(n_frames)` returns the eye state per frame: two or three frames at the line, two blinks, off
  the metronome.

Checked with `out/qanaa/face_states_check.png`: side and front, with the wig and bald, in open, blink
and talk-open. The wig is provably a layer: the bald renders are the same head with `hair=None`.

Per-frame states, for a shot to call (no engine edit):
- `use(headlib, out, state)` points `headlib.DIR` at one state directory for the frame and clears the
  cache. `state_at(i, n_frames, fps, speaking=)` returns the state a frame should read: a blink wins
  over the mouth, and `talk()` gives the mouth envelope while a line is spoken.
- `python tools/qanaa_face.py demo girl|bald` renders the blink and the mouth at film scale into
  `out/qanaa/face_blink_strip_<name>.png`.

Checked: `out/qanaa/face_blink_strip_girl.png` and `_bald.png` - open, half, closed, half, open, and the
mouth opening, both characters, in the engine's own frame. Blink is four frames at 24 fps (167 ms) and
lands at 0.33 and 0.71 of a clip.

Known: the side base head carries an unfilled outline tab at the back of the head (`heads/square/base/side.png`);
with hair it is covered, on the bald side view it reads as a small bracket. The side `ears` layer is empty.
That is in the base asset, so it is left alone.
