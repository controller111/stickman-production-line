# heads/square

One skull, and everything else as a swappable layer. A character is a composition, not a separate head.

- `base/`  the skull box with its small nose bump, nothing else (front/side/back + `{"neck":[x,y]}`)
- `hair/`  `long`, `short`
- `eyes/`  `girl`, `boy`, `closed`, `sleepy`, `crying`
- `brows/` `boy` (the girl has none)
- `mouth/` `neutral`, `smile`, `open`, `sad`, `laugh`, `tongue`, `o`
- `ears/`
- `girl/`, `boy/`  presets: base + hair + ears + eyes (+ brows) + mouth. `girl/` also carries the ten
  expressions `00_neutral` .. `09_worried`.

Every layer of a view shares one canvas, so a character is just the layers alpha-composited in the
order base, hair, ears, eyes, brows, mouth. Built by `bodies/stickman/tools/qanaa_heads.py`.
