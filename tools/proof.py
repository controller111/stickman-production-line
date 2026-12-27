import json, sys
import f1_film as M, film as FILM
if FILM.SCRIM is None: FILM.SCRIM = FILM.scrim()
T=json.load(open("/workspace/film/timing1n.json")); cps=T["captions"]
def with_cap(t):
    im=M.frame(t)
    c=next((c for c in cps if c["start"]<=t<c["end"]), None)
    if c:
        im.paste(FILM.SCRIM,(0,M.FH-520),FILM.SCRIM)
        ci=M.cap_img(c["text"]); im.paste(ci,(0,0),ci)
    return im
for t in (10,60,110,160,200):
    with_cap(t).crop((0,1500,1080,1900)).save(f"/tmp/capband_{t}.png")
for t in (165,186,205):
    M.frame(t).crop((0,0,1080,420)).save(f"/tmp/skyband_{t}.png")
print("ok")
