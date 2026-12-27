import sys, json
sys.path.insert(0, "/workspace/film")
import film, shots as S

idx = int(sys.argv[1]); part = sys.argv[2]
plan = S.PLANS[str(idx)]
T = json.load(open(f"/workspace/film/timing{idx}.json"))
dur = T["duration"]
mid = float(sys.argv[3]) if len(sys.argv) > 3 else dur / 2
if part == "a":
    print(film.render(idx, plan, t_start=0.0, t_end=mid, out_name=f"v{idx}a", audio=False))
elif part == "b":
    print(film.render(idx, plan, t_start=mid, t_end=dur, out_name=f"v{idx}b", audio=False))
else:
    print(film.stitch(idx, [f"{film.OUT_DIR}/v{idx}a.mp4", f"{film.OUT_DIR}/v{idx}b.mp4"]))
