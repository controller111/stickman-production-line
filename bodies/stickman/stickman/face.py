"""Performance for his head set: the mouth, the eyelids and the gaze, driven by a timing track.

The art is his. Nothing here draws a mouth or an eye: the pieces come from the rig that
tools/yassin_face_rig.py cut out of the layers he sent (characters/slim/head/yassin2/rig).

How a shot uses it:

    from stickman import face
    track = face.mouth_track([(0.00, 0.22, 'closed'), (0.22, 0.46, 'open'), ...])
    blinks = face.blink_schedule(t_end=6.0, seed=3)
    for f in range(n):
        t = f / 24.0
        draw.character(img, O, WIN, org, hpx, 'closed',
                       face=dict(shape=track(t), eyes=face.eyelid(t, blinks),
                                 gaze=face.gaze(t, [(1.0, -0.012, 0.0), (2.5, 0.0, 0.0)])))

`shape` is one of the rig's mouths, `eyes` one of open / half / quarter / closed, and `gaze`
is an offset in figure heights (x to his left is negative, y up is positive).
"""
import random

SHAPES = ('closed', 'flat', 'smile', 'o', 'open', 'teeth', 'grit', 'wide', 'pout')
EYES = ('open', 'half', 'quarter', 'closed')

# one mouth per class of sound, the way a lip-sync chart does it. Arabic and English letters
# both land on the same nine mouths, because nine is what his face set gave us. A syllable takes
# the most open sound in it: "قاعد" opens on its alif, it does not stay shut on its qaf.
_CLASSES = (
    ('open',  'aā' + 'اأإآ' + 'هع'),
    ('o',     'ou' + 'وؤ' + 'ض'),
    ('teeth', 'ei' + 'يى' + 'سصث' + 'sh'),
    ('grit',  'sztd' + 'ستدذظز' + 'th' + 'كق'),
    ('flat',  'mbp' + 'مبپ' + 'fv' + 'فڤ'),
    ('closed', 'lrn' + 'لرن' + 'jych' + 'جشغخحء'),
)


def shape_for(sound):
    """the mouth for one sound, a letter, or a whole syllable"""
    s = (sound or '').strip().lower()
    if not s:
        return 'closed'
    if s in SHAPES:
        return s
    for shape, letters in _CLASSES:
        if any(ch in letters for ch in s):
            return shape
    return 'closed'


def mouth_track(cues):
    """cues: [(start, end, sound or shape), ...] in seconds. Returns a function of time."""
    fixed = [(float(a), float(b), shape_for(c)) for a, b, c in cues]

    def at(t):
        best = 'closed'
        for a, b, sh in fixed:
            if a <= t < b:
                return sh
            if t >= b:
                best = sh
        return 'closed' if t < fixed[0][0] else best
    return at


def syllables(words, t0=0.0, rate=0.28, gap=0.06):
    """a rough track straight from words: each syllable gets its own mouth and a short shut
    between words. Good enough to read as speech; a real track from the voice recording is
    better, and this takes one whenever it exists."""
    cues = []
    t = t0
    for w in words:
        parts = [p for p in str(w).split('-') if p]
        for i, p in enumerate(parts):
            d = rate * (1.0 if len(p) < 3 else 1.25)
            cues.append((t, t + d, p))
            t += d
            if i == len(parts) - 1:
                cues.append((t, t + gap, 'closed'))
                t += gap
    return cues


def blink_schedule(t_end, seed=0, first=None, double=0.22):
    """when he blinks. Not on a beat: the gap moves between 2.4 and 5.2 seconds, and about one
    blink in five is a double. That is what stops it reading as a metronome."""
    rng = random.Random(seed)
    t = float(first) if first is not None else rng.uniform(1.0, 2.4)
    out = []
    while t < t_end:
        out.append(t)
        if rng.random() < double:
            out.append(t + rng.uniform(0.34, 0.48))
        t += rng.uniform(2.4, 5.2)
    return out


_BLINK = ((1.0 / 24, 'half'), (2.0 / 24, 'quarter'), (4.0 / 24, 'closed'),
          (5.0 / 24, 'quarter'), (6.0 / 24, 'half'))


def eyelid(t, blinks):
    """open, half, quarter, closed, quarter, half, open: about a quarter of a second"""
    for b in blinks:
        dt = t - b
        if -1e-9 <= dt < 6.0 / 24:
            for edge, state in _BLINK:
                if dt < edge:
                    return state
            return 'half'
    return 'open'


def gaze(t, keys):
    """keys: [(time, x, y), ...] in figure heights, held until the next key. Returns the offset
    in the same units, and it is what the eyes look at; the head turns separately in the pose."""
    if not keys:
        return (0.0, 0.0)
    keys = sorted(keys)
    x, y = keys[0][1], keys[0][2]
    for k in keys:
        if k[0] <= t:
            x, y = k[1], k[2]
    return (float(x), float(y))
