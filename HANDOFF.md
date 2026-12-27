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
