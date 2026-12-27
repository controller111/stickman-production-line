# Outfit prompt for the image generator (side view templates)

Generate the sheet first: `python master_body/run.py --contact tmp.png --templates-dir out/templates` -> `out/templates/templates_side.png` (4096x2304) and `templates_side.json` (x, y, w, h and joint origin of every piece).
Attach `templates_side.png` and paste:

```
The attached image is a sheet of blank silhouette templates of a cartoon body (light blue-grey shapes, black outlines, orange joint rings), side view. Paint ONE outfit onto it. 

HARD RULES
1. Same canvas size (4096x2304). Every piece stays at EXACTLY the same position, size and shape. Do not move, resize, rotate, add or remove any piece. White background stays pure white.
2. Paint the clothes INSIDE each silhouette only. Never paint outside an outline. Keep every black outline and every orange joint ring exactly as they are, on top of the clothes.
3. Flat cartoon colours, the same black outline weight, at most one soft shadow tone per colour, no gradients, no textures, no logos, no text.
4. Pieces and what goes on them: torso = shirt/jacket (collar at the neck) | upper arm (two copies) = sleeve | forearm (two copies) = bare skin in this orange: (255,152,32), unless the outfit has long sleeves | thigh (two copies) and shin (two copies) = trousers/shorts | foot = shoe.
5. The two copies of the same piece get IDENTICAL clothing (one is the near limb, one the far limb).
6. Clothing must end exactly at the joint rings, with no gap and no overlap past the ring.

OUTFIT: [describe it here: colours, garment type, length of sleeves and trousers]
```

How the result is used: each rectangle of `templates_side.json` is cropped out of the returned sheet, masked with the template's own silhouette, and drawn over the matching body piece with the same pivot. Long garments (abaya, thobe, jalabiya): one extra piece hangs from the hip and covers both legs; see MASTER_BODY_REFERENCE_AR.md section 7.
