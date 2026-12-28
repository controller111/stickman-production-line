# heads/square/girl

Her head, built the same way as `heads/square/spiky/`: the bare square head from
`heads/square/head_3views-8f8a55d6.png`, her long brown hair traced from the character sheet she
sent, and the ten expressions.

- `front.png` `side.png` `back.png` — head with hair, no expression.
- `front.json` `side.json` `back.json` — `{"neck":[x,y]}`, the neck point in that canvas.
- `00_neutral` `01_happy` `02_surprised` `03_sad` `04_angry` `05_silly` `06_laughing` `07_sleepy`
  `08_crying` `09_worried` — the ten expressions, front only.
- Rebuild with `bodies/stickman/tools/qanaa_girl_head.py`.

Eye: a solid black oval (no white, no pupil, no separate brow). Sleep is a closed arc, sad a
slanted line. Mouths are the expression-sheet shapes restyled to the sheet's line weight.
