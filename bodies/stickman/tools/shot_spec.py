#!/usr/bin/env python3
"""The per-shot spec for the 47 shots: one row each, everything the build loop needs.

Written from the shot table, the caption file, the plates themselves and the voice track. The
caption windows in here are the current ones; the re-time replaces them and the mouth events are
recomputed from the corrected windows.

    python3 shot_spec.py
"""
import json
import os

FILMS = '/workspace/stickman-production-line/bodies/stickman/films/qanaa'
OUT_JSON = '/downloads/qanaa_shot_spec.json'
OUT_CSV = '/downloads/qanaa_shot_spec.csv'

# who is in the frame on each plate, and what the light is doing on it
PLATE = {
    1:  dict(who=[], light='television off-screen left', swing=0.045, note='empty living room'),
    2:  dict(who=[], light='television screen itself', swing=0.060, note='screen close, symbols'),
    3:  dict(who=['presenter'], light='studio lights behind', swing=0.030, note='presenter, paper'),
    4:  dict(who=['girl'], light='television', swing=0.045, note='girl seated with teddy'),
    5:  dict(who=['girl'], light='television', swing=0.045, note='girl standing by the sofa'),
    6:  dict(who=['girl'], light='television', swing=0.045, note='girl seated, closer'),
    7:  dict(who=['presenter'], light='studio lights behind', swing=0.030, note='presenter, angry'),
    8:  dict(who=['girl'], light='television', swing=0.045, note='her face, close'),
    9:  dict(who=['girl', 'boy'], light='bedside lamp', swing=0.020, note='bedroom, boy asleep'),
    11: dict(who=['presenter'], light='studio lights behind', swing=0.030, note='presenter, living room on the screen behind'),
    12: dict(who=['girl', 'boy'], light='television', swing=0.045, note='both children on the rug'),
    13: dict(who=['girl'], light='refrigerator', swing=0.025, note='kitchen, glass of water'),
    14: dict(who=[], light='television across the table', swing=0.030, note='glass and remote'),
    15: dict(who=['presenter'], light='studio lights behind', swing=0.030, note='presenter, eyes wide'),
    16: dict(who=['presenter'], light='studio lights behind', swing=0.030, note='presenter, mouth open'),
    17: dict(who=['girl'], light='television', swing=0.045, note='her face, close'),
    18: dict(who=[], light='light under the door', swing=0.015, note='back door, knocking'),
    19: dict(who=['girl', 'boy'], light='corridor light', swing=0.015, note='corridor, boy at the door'),
    20: dict(who=['girl', 'boy'], light='corridor light', swing=0.015, note='hands on the door handle'),
    21: dict(who=['presenter'], light='studio lights behind', swing=0.030, note='presenter, paper across his face'),
    22: dict(who=['girl'], light='television', swing=0.045, note='girl standing, looking'),
    23: dict(who=['girl', 'boy'], light='television', swing=0.045, note='both children, teddy'),
    24: dict(who=['girl'], light='television', swing=0.045, note='girl alone in the dark'),
    25: dict(who=[], light='television screen itself', swing=0.060, note='advertisement, her as a cartoon'),
    26: dict(who=['girl'], light='television', swing=0.045, note='her profile, large'),
    27: dict(who=['girl', 'boy', 'father'], light='room light, warm', swing=0.020, note='father in the doorway'),
}

# the presenter speaks here; windows are the current caption windows, replaced by the re-time
PRESENTER_LINES = {
    8:  [(36.42, 43.22, 'الطفلة هتقوم وتطفي نور الصالة')],
    12: [(62.73, 70.02, 'خبر عاجل. طفلة اتاخدت من بيتها في شارع...')],
    18: [(108.11, 111.90, 'الطفلة لسه في البيت')],
    22: [(127.41, 131.27, 'الطفلة شربت المية'), (134.15, 140.74, 'الطفلة شربت المية')],
    31: [(180.50, 187.01, 'الطفلة فتحت الباب الخلفي')],
    32: [(191.43, 203.71, 'السطر، بصوتها')],
}
# her own spoken lines
HER_LINES = {
    15: [(88.59, 95.75, 'التليفزيون بيتكلم عني')],
    30: [(173.43, 177.65, 'متفتحش')],
    32: [(186.89, 189.80, 'أنا مش هفتح')],
    34: [(203.59, 205.48, 'لأ')],
    41: [(242.86, 246.52, 'حكيت له')],
}
# where her face is actually on screen: the shot's PLATE decides, not the caption window
HER_REACTION_SHOTS = {14: 'p12', 21: 'p12', 22: 'p13', 35: 'p8', 39: 'p23', 41: 'p26', 43: 'p26'}
HER_SPEECH_SHOTS = {41: 'p26'}          # the only shot where she speaks and is visible
# plates whose face is big enough on screen for a blink to be seen at all
BLINK_PLATES = {3, 4, 6, 7, 8, 11, 12, 15, 16, 17, 21, 22, 23, 24, 26}


def main():
    shots = json.load(open(os.path.join(FILMS, 'shots_v5.json')))
    rows = []
    t = 0.0
    for i, s in enumerate(shots):
        plate, dur, cam, cx, cy = s
        p = PLATE[plate]
        in_, out_ = t, t + dur
        t = out_
        moves = []
        if p['light']:
            moves.append('light: %s, %.1f%% swing' % (p['light'], 100 * p['swing']))
        for who in p['who']:
            if who in ('girl', 'boy', 'father'):
                moves.append('%s: body drift, blink' % who)
        if p['who'] == ['presenter']:
            moves.append('presenter: eyes, paper in his hands')
        if plate in (20,):
            moves.append('hands: small pull on the handle')
        if plate in (18,):
            moves.append('knock marks')
        if plate in (2, 25):
            moves.append('the picture on the screen')
        if plate in (4, 6, 12, 22, 23, 24, 26):
            moves.append('television glow on the wall, rug and on her')
        blinks = []
        for who in p['who']:
            if who in ('girl', 'boy', 'presenter', 'father') and plate in BLINK_PLATES:
                phase = round(0.6 + 0.45 * ((i * 7 + len(who)) % 5), 2)
                k = phase
                while k < dur - 0.2:
                    blinks.append([who, round(in_ + k, 2), round(in_ + k + 0.13, 2)])
                    k += 2.4 + 0.35 * ((i + len(blinks)) % 4)
        # The mouth column carries speech events, not caption windows. Her voice is heard over
        # most of the film while the camera is on something else, so her mouth moves in the one
        # shot where she speaks and is on screen, plus a brief shape change where a reaction lands
        # on a visible face. The presenter has no separate voice on the track, so his mouth does
        # not move at all.
        mouths = []
        if (i + 1) in HER_SPEECH_SHOTS and 'girl' in p['who']:
            for a, b, txt in HER_LINES[i + 1]:
                mouths.append(['girl', a, b, txt])
        elif (i + 1) in HER_REACTION_SHOTS and 'girl' in p['who']:
            t_r = round(in_ + 0.5 * dur, 2)
            mouths.append(['girl', t_r, round(t_r + 0.09, 2), 'reaction, two frames'])
        rows.append(dict(shot=i + 1, plate=plate, t_in=round(in_, 3), t_out=round(out_, 3),
                         dur=round(dur, 3), cam=cam, cam_centre=[cx, cy],
                         who=p['who'], note=p['note'], light=p['light'], swing=p['swing'],
                         moves=moves, blinks=blinks, mouths=mouths))
    json.dump(rows, open(OUT_JSON, 'w'), ensure_ascii=False, indent=1)
    with open(OUT_CSV, 'w', encoding='utf-8') as f:
        f.write('shot,plate,in,out,dur,cam,who,light,swing,moves,blinks,mouths,note\n')
        for r in rows:
            f.write('%d,%d,%.3f,%.3f,%.3f,%s,%s,%s,%.3f,"%s","%s","%s","%s"\n' % (
                r['shot'], r['plate'], r['t_in'], r['t_out'], r['dur'], r['cam'],
                ' + '.join(r['who']) or '-', r['light'], r['swing'],
                '; '.join(r['moves']),
                '; '.join('%s@%.2f' % (b[0], b[1]) for b in r['blinks']),
                '; '.join('%s %.2f-%.2f' % (m[0], m[1], m[2]) for m in r['mouths']),
                r['note']))
    print('wrote', OUT_JSON, OUT_CSV)
    print('shots %d  total %.2f s' % (len(rows), rows[-1]['t_out']))
    print('shots with a mouth event:', sum(1 for r in rows if r['mouths']))
    print('shots with a blink:', sum(1 for r in rows if r['blinks']))
    print('blink count:', sum(len(r['blinks']) for r in rows))


if __name__ == '__main__':
    main()
