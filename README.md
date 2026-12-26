# خط إنتاج الستيكمان · Stickman Production Line

> **This repository is a separate line.** It is not related to `faceless-video-pipeline`: different code, different history, no shared branches and no merge.
> **هذا المستودع خط منفصل تمامًا.** لا علاقة له بمستودع `faceless-video-pipeline`، لا كود مشترك ولا تاريخ مشترك ولا فروع مشتركة.

A parametric stickman character for the channel's films: a measured body spec, a wardrobe drawn in code, a motion set, and the head layers, plus the render scripts that turn them into character sheets and video.

شخصية ستيكمان مبنية على مقاسات: مواصفات جسم مقيسة، ولبس مرسوم بالكود، ومجموعة حركات، وطبقات الرأس، مع سكربتات تنتج أوراق الشخصية والفيديو.

## المجلدات / What each folder is for

| Path | What it holds | إيه اللي جواه |
|---|---|---|
| `stickman/` | The engine package: `pose.py` (skeleton and forward kinematics), `solve.py` (limb solving), `draw.py` (body, clothes, accessories, heads), `head.py` (head layers and mouth states), `motion.py` (motion loader), `talk.py` (mouth motion from audio) | محرك الرسم: الهيكل، حل الأطراف، الجسم واللبس، الرأس والفم، تحميل الحركات، تحريك الكلام |
| `characters/slim/spec.json` | The character spec: every joint as a fraction of H, skin colours, limb widths, neck and chin offsets, head pivots. Measured on `ref/turnaround.png` | مواصفات الشخصية: كل مفصل كنسبة من الطول، ألوان الجلد، سُمك الأطراف، محاور الرأس |
| `characters/slim/outfits.json` | The wardrobe: one line per outfit, colours and parts only, no code | الدولاب: سطر لكل طقم، ألوان وقطع من غير كود |
| `characters/slim/head/` | The head layers per view: `front_head.png`, `front_hair.png`, `front_mouth_closed/half/open.png`, the same for `side_` and `back_` | طبقات الرأس لكل اتجاه: الرأس والشعر وحالات الفم |
| `motions/` | Motion files: `walk`, `walk_slow`, `run`, `sit`, `jump`, `flight`, `talk`, `expressions`, `sockets`, and `audio/speech_ar.wav` used by the talk demo | ملفات الحركة، ومقطع صوتي لتجربة الكلام |
| `ref/` | The reference sheets the spec was measured from (`turnaround.png`, `outfits.png`) | الأوراق المرجعية اللي المقاسات اتاخدت منها |
| `tests/` | Smoke test: draws every outfit in every view | اختبار سريع: يرسم كل طقم في كل اتجاه |
| `run.py` | The render entry point: sheets, video, talk | نقطة التشغيل: الأوراق، الفيديو، الكلام |

## التشغيل / Running it

```bash
pip install numpy opencv-python pillow

python run.py sheets                                  # character sheets into out/
python run.py video walk side school                  # a walk cycle, side view, school outfit
python run.py video run front hero                    # front view, run, hero outfit
python run.py talk front thobe motions/audio/speech_ar.wav
python -m unittest tests/test_slim.py
```

Views are `front`, `side`, `back`. Motions are the file names in `motions/`.

## إضافة لبس جديد / How to add a new outfit

**The file:** `characters/slim/outfits.json`. One entry per outfit. The key is the outfit name you will pass to `run.py`; the value is the fields below. Nothing else changes, and no Python is edited.

**The fields** (only `top` is required; everything else is optional):

| Field | Type | Meaning |
|---|---|---|
| `top` | `"#rrggbb"` | Torso garment colour |
| `sleeve` | `0.0`–`1.0` | Sleeve length: `0.42` short, `1.0` long |
| `sleeve_color` | `"#rrggbb"` | Sleeve colour when it differs from the top |
| `trim` | `"#rrggbb"` | Collar and cuff trim |
| `shorts` | `"#rrggbb"` | Shorts to the knee |
| `pants` | `"#rrggbb"` | Full-length trousers |
| `shirt_front` | `"#rrggbb"` | Shirt showing at the chest under a jacket |
| `tie` | `"#rrggbb"` | Tie |
| `belt` | `"#rrggbb"` | Belt |
| `robe` | `"#rrggbb"` | Long robe to the ankles |
| `coat` | `"#rrggbb"` | Open long coat over the top |
| `scarf` | `"#rrggbb"` | Scarf at the neck |
| `cape` | `"#rrggbb"` | Cape behind the body |
| `puffy` | `true` | Padded jacket seams |
| `stripes` | `"#rrggbb"` | Horizontal stripes on the top |
| `emblem` | `"ball"`, `"bolt"`, `"badge"` | Chest emblem |
| `hat` | `"ghutra"`, `"shemagh"`, `"beanie"`, `"thief"`, `"police"`, `"turban"` | Headwear |
| `face` | `"mask"`, `"mustache"` | Face addition |
| `hold` | `"bag"`, `"axe"`, `"staff"` | Prop held in the right hand |
| `back` | `"backpack"` | Backpack |
| `neckwear` | `"stethoscope"` | Neck accessory |
| `shoes` | `["bare"]` or `["sneaker"\|"dress"\|"boot"\|"sandal", "#rrggbb"]` | Footwear |

**Worked example.** To add a librarian, open `characters/slim/outfits.json` and add one line:

```json
"librarian": {"top": "#7a5cc0", "sleeve": 0.42, "trim": "#ffffff", "shirt_front": "#ffffff", "pants": "#2b2b33", "belt": "#111114", "shoes": ["dress", "#2b2b33"]}
```

Then draw it:

```bash
python run.py video walk side librarian
python run.py sheets            # librarian now appears in out/outfits_front.png, _side and _back
```

That is the whole change: one line in one JSON file.

## ملاحظات / Notes

- The skin is one continuous line over the joints: no cuts, no rings.
- Clothes and headwear are drawn in code in the style of `ref/outfits.png`; they are not cut from it, so details are simpler than the drawing.
- The side walk is taken from the approved walk angles; the other motions come from the same JSON files.
- Foot sliding in the side walk is still there, the same as in the older engine.
- Sockets are wired to the joints but have not been tested with attachments on this body yet.
