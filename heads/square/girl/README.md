# heads/square/girl

Her head, built the same way as `heads/square/spiky/`.

- Head and face: cut from her own sheet `bodies/stickman/films/qanaa/assets/girl_head_3views.jpg`.
  Rounded top corners, **no brows**, two big vertical black oval eyes (20x56 on a 336x341 head, at
  x 0.357 / 0.702 and y 0.651), a small nose arc, angled ears. The tongue in that drawing is her
  mouth, so it is taken out of the base head and drawn back only on `05_silly`.
- Hair: one closed ring per view, drawn from the character sheet she sent: face open, fringe swept to
  one side, the mass wider than the head and falling onto the shoulders, no ears on the back view,
  lighter strand lines inside.
- `front.json` / `side.json` / `back.json` are `{"neck":[x,y]}` in canvas pixels: the chin centre,
  which is the point the engine puts on the body's neck.
- `00_neutral` .. `09_worried`: the same face, mouth changed (tongue only on `05_silly`).

Rebuild with `bodies/stickman/tools/qanaa_girl_head.py`.
