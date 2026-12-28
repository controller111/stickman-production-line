# His source art

Everything in this folder is the artist's own drawing, committed so the line can be rebuilt from the
repo alone. Nothing here is generated, retouched or redrawn by the pipeline.

| file | what it is | where the layers come from |
| --- | --- | --- |
| `face_sheet_features.svg` | the face sheet: 2048 x 3456, three groups (`front_features`, `side_features`, `mouth_features`), 12 paths by colour - black, white, tears `#5BC8E8`, hearts `#E83E6B`, brows `#6B3410`. A 4-column grid of expression cells: rows 1-3 and 7-8 front, rows 4-6 and 9 side. md5 `88c103b59c7b3b56e03c4eceee0c8ee`. | `tools/qanaa_face_slice.py` splits it into 36 cells and, inside each cell, into brow / eyes / mouth by height, then renders each part back out of the vector at full resolution and crops it to its ink. Output: `films/qanaa/assets/face_sheet/slices/` (89 PNGs), `index_raw.json`, `sheet_full.png`. The slices mounted on the head come from here. |
| `card_heads_a.jpg`, `card_heads_b.jpg`, `card_heads_c.jpg` | the three reference cards: 4 x 3 grids of his finished heads, used for colour and proportion checks (face colour 255,146,1). | reference only, not cut. |
| `card_wig_ref.jpg` | the wig reference card. | reference only. |

The wigs are his too, and live one level up as `girl_short_wig_only.svg` and `girl_ponytail_wig.svg`
(2048 x 1152, three views: front, side, back). `films/qanaa/assets/wig_svg/` holds their rasterised
copies with the ink box of each view in `meta.json`.

What the pipeline makes from this art lives beside it, not here: `adopted_head/` (the bare head plus
the face layers, and the cleaned copies), `face_sheet/`, `wig_ref/` (the cuts mounted on the head) and
`wig_svg/`. The head layers the engine reads are installed into `characters/slim/head/` by
`tools/qanaa_adopted_head.py`, driven by `characters/slim/head/face_slots.json`.
