import json, sys, subprocess
from fontTools.ttLib import TTFont
import art
FONT = art.FONT_CAP
tt = TTFont(FONT); cmap=set()
for t in tt['cmap'].tables: cmap |= set(t.cmap.keys())
bad_total = 0
for i in (1,2,3,4):
    r = json.load(open(f'/workspace/film/timing{i}.json'))
    bad = {}
    for c in r['captions']:
        for ch in c['text']:
            if ch == ' ': continue
            if ord(ch) not in cmap:
                bad.setdefault(ch, []).append(c['text'])
    bad_total += len(bad)
    print(f"v{i}: {len(r['captions'])} captions, missing glyphs: {[(ch, hex(ord(ch)), len(v)) for ch,v in bad.items()]}")
print("TOTAL missing codepoints across four films:", bad_total)
