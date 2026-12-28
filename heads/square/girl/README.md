# heads/square/girl

Her head, built the same way as `heads/square/spiky/`.

- The head, brows, black oval eyes, nose and neutral mouth are the sheet's own:
  `heads/square/head_3views-8f8a55d6.png` (front `(51,93)-(411,377)`, side `(513,77)-(882,394)`,
  back `(990,93)-(1350,377)`).
- The hair is hand-drawn as smooth spline shapes off the character sheet she sent
  (`bodies/stickman/films/qanaa/assets/character_sheet.jpg`): parted, fringe swept to one side, face
  open from just above the brows down, the mass falling past the chin onto the shoulders, ears clear.
- `front.png`, `side.png`, `back.png` carry the neutral face. `front.json` / `side.json` /
  `back.json` are `{"neck":[x,y]}` in canvas pixels.
- `00_neutral` .. `09_worried` are the ten expressions on the front head: the mouth changes, and the
  eyes change for surprised (wide), angry, silly (wink), laughing (happy shut), sleepy (closed) and
  crying (squeezed + tears).

Rebuild with `bodies/stickman/tools/qanaa_girl_head.py`.
