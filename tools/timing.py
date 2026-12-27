#!/usr/bin/env python3
"""Align script sentences to the voice track using ffmpeg silence boundaries."""
import json, re, subprocess, sys, os

AUD = "/workspace/film/audio"
SCR = "/workspace/film/scripts"


def dur(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip()
    return float(out)


def silence_boundaries(audio, noise="-33dB", d=0.18):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", audio, "-af",
                        f"silencedetect=noise={noise}:d={d}", "-f", "null", "-"],
                       capture_output=True, text=True)
    ends = [float(m) for m in re.findall(r"silence_end: ([0-9.]+)", p.stderr)]
    starts = [float(m) for m in re.findall(r"silence_start: ([0-9.]+)", p.stderr)]
    return starts, ends


def units_of(text):
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[\.\!\?؟])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def align(units, boundaries, total):
    """Pick len(units)-1 boundaries minimising deviation from char-proportional targets."""
    w = [max(8, len(u)) for u in units]
    W = sum(w)
    targets, acc = [], 0
    for x in w[:-1]:
        acc += x
        targets.append(total * acc / W)
    B = [b for b in boundaries if 0.5 < b < total - 0.5]
    n, m = len(targets), len(B)
    if n == 0:
        return [0.0, total]
    INF = float("inf")
    dp = [[INF] * m for _ in range(n)]
    back = [[-1] * m for _ in range(n)]
    for j in range(m):
        dp[0][j] = abs(B[j] - targets[0])
    for k in range(1, n):
        for j in range(m):
            best, bi = INF, -1
            for p in range(j):
                v = dp[k - 1][p] + abs(B[j] - targets[k])
                if v < best:
                    best, bi = v, p
            dp[k][j], back[k][j] = best, bi
    # choose best final
    jb = min(range(m), key=lambda j: dp[n - 1][j])
    picks = [0] * n
    for k in range(n - 1, -1, -1):
        picks[k] = jb
        jb = back[k][jb]
    times = [0.0] + [B[j] for j in picks] + [total]
    # enforce monotone + min length
    for i in range(1, len(times)):
        if times[i] <= times[i - 1] + 0.4:
            times[i] = times[i - 1] + 0.4
    return times


def split_caption(text, limit=44):
    words = text.split()
    chunks, cur = [], ""
    for wd in words:
        cand = (cur + " " + wd).strip()
        if len(cand) > limit and cur:
            chunks.append(cur)
            cur = wd
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    # merge a tiny tail into the previous chunk
    if len(chunks) > 1 and len(chunks[-1]) < 12:
        chunks[-2] += " " + chunks[-1]
        chunks.pop()
    return chunks


def build(idx):
    audio = f"{AUD}/v{idx}.m4a"
    text = open(f"{SCR}/s{idx}.txt", encoding="utf-8").read()
    T = dur(audio)
    starts, ends = silence_boundaries(audio)
    units = units_of(text)
    times = align(units, ends, T)
    out_units, caps = [], []
    for i, u in enumerate(units):
        s, e = times[i], times[i + 1]
        out_units.append({"text": u, "start": round(s, 3), "end": round(e, 3)})
        chunks = split_caption(u)
        w = [len(c) for c in chunks]
        W = sum(w)
        acc = s
        for c, ww in zip(chunks, w):
            d = (e - s) * ww / W
            caps.append({"text": c, "start": round(acc, 3), "end": round(acc + d, 3)})
            acc += d
    return {"video": idx, "duration": T, "units": out_units, "captions": caps}


if __name__ == "__main__":
    for i in (1, 2, 3, 4):
        r = build(i)
        json.dump(r, open(f"/workspace/film/timing{i}.json", "w"), ensure_ascii=False, indent=1)
        print(f"v{i}: {r['duration']:.1f}s units={len(r['units'])} captions={len(r['captions'])}")
        for u in r["units"][:3]:
            print(f"   {u['start']:6.1f}-{u['end']:6.1f} {u['text'][:60]}")
