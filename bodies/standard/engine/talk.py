"""Lip sync from the loudness of a WAV file (language independent) + expressions + blinking."""
import os, wave, shutil, subprocess, numpy as np
from PIL import Image
from . import head, motion, front_back as fb, side

def read_wav(path):
    with wave.open(path, 'rb') as w:
        if w.getsampwidth() != 2: raise ValueError('need a 16-bit PCM WAV')
        a = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float64)/32768.0
        return a.reshape(-1, w.getnchannels()).mean(1), w.getframerate()

def syllables(samples, rate, cfg):
    """syllable nuclei = separate peaks of the voiced-band energy. -> (envelope_dB, hop_s, peak_indices, speech_gate)"""
    hop, win = int(rate*0.01), int(rate*0.025)
    f = np.fft.rfftfreq(win, 1.0/rate); band = (f >= 250) & (f <= 2500); low = f < 1000
    pad = np.pad(samples, (win//2, win)); env, voiced = [], []
    for i in range(0, len(samples), hop):
        p = np.abs(np.fft.rfft(pad[i:i+win]*np.hanning(win)))**2
        env.append(p[band].sum()); voiced.append(p[low].sum() > 0.5*p.sum())
    env = np.convolve(np.array(env), np.hanning(7)/np.hanning(7).sum(), 'same')
    db = 10*np.log10(env+1e-12); ref = np.percentile(db, 95)
    gate = (db > ref-cfg['gate_db']) & (env > 1e-6)
    peaks = []
    for i in range(1, len(db)-1):
        if not (gate[i] and voiced[i] and db[i] >= db[i-1] and db[i] > db[i+1]): continue
        if peaks:
            dip = db[peaks[-1]:i+1].min()
            if i-peaks[-1] < cfg['min_gap_ms']//10 or min(db[i], db[peaks[-1]])-dip < cfg['dip_db']:
                if db[i] > db[peaks[-1]]: peaks[-1] = i       # same syllable: keep the stronger point
                continue
        peaks.append(i)
    return db, hop/rate, peaks, gate

def mouth_track(samples, rate, fps, cfg):
    """open once per syllable (how loud it is does not matter), half between syllables, closed in pauses"""
    n = int(np.ceil(len(samples)/rate*fps))
    if np.abs(samples).max() < 1e-3: return ['closed']*n
    db, hop, peaks, gate = syllables(samples, rate, cfg)
    at = lambda f: min(int((f+0.5)/fps/hop), len(db)-1)
    out = ['half' if gate[at(f)] else 'closed' for f in range(n)]
    for i in peaks:
        f = min(int(i*hop*fps), n-1)
        for g in range(f, min(f+cfg['open_frames'], n)): out[g] = 'open'
    return out

def face(mot, mouths, f):
    """layer choice for frame f"""
    E = motion.load('expressions'); t = f/mot['fps']
    name = [n for s, n in mot['expressions_timeline'] if s <= t][-1]; e = E[name]
    m = mouths[f]; eyes = e['eyes']
    every = int(round(mot['blink']['every_s']*mot['fps']))
    if f % every >= every-mot['blink']['frames'] and eyes == 'neutral': eyes = 'blink'
    return dict(mouth=e['rest_mouth'] if m == 'closed' else m, eyes=eyes, brows=e['brows'])

class Speaker:
    def __init__(self, view, mot, cache_dir, look=None):
        self.view, self.mot, self.dir = view, mot, cache_dir
        self.look = dict(mot.get('head', {}), **(look or {})); self.cache = {}
        os.makedirs(cache_dir, exist_ok=True)
        if view == 'side':
            self.S, self.base = side.build(); self.rest = side.rest_channels(self.base)
        else:
            self.V = fb.View(view); self.stand = motion.load('jump')        # frame 0 of jump = standing still

    def frame(self, f, mouths):
        look = dict(self.look, **face(self.mot, mouths, f)); key = tuple(sorted(look.items()))
        if key not in self.cache:
            if self.view == 'side':
                path = os.path.join(self.dir, 'head_%d.png' % len(self.cache)); head.save_png('side', path, **look)
                from masterbody import walk, kit
                body = walk.Body(self.S, kit.build(self.S, walk.HP), path)
                t, h = body.P['torso'], body.P['head']           # new heads sit exactly on the neck joint
                neck_y = self.S['y']['neck']-self.S['y']['hip']
                h.rawattach = (t.origin[0], t.origin[1]+neck_y*t.hp)
                fig = side.figure(body, {}, self.rest)
                a = fig[..., 3:4]/255.0
                img = fig[..., :3]+fb.background()*(1-a)
            else:
                fig, _, met = self.V.figure(self.stand, 0.0, head=head.compose(self.view, **look))
                x0, y0, x1, y1 = met['area']; img = fb.background().astype(np.float32).copy()
                img[y0:y1, x0:x1] = fig[..., :3]+img[y0:y1, x0:x1]*(1-fig[..., 3:4]/255.0)
            self.cache[key] = img
        return fb.scenebg.finish(self.cache[key], f)

def add_audio(video, wav):
    ff = shutil.which('ffmpeg')
    if not ff: return False
    tmp = video+'.tmp.mp4'
    subprocess.check_call([ff, '-y', '-loglevel', 'error', '-i', video, '-i', wav, '-c:v', 'copy', '-c:a', 'aac', '-shortest', tmp])
    os.replace(tmp, video); return True

def test_signal(path, seconds=10.0, rate=16000):
    """NOT SPEECH: syllable-like bursts and pauses, only to show that the mouth follows the sound"""
    rng = np.random.default_rng(3); a = np.zeros(int(seconds*rate)); t = 0.2
    while t < seconds-0.4:
        for _ in range(rng.integers(3, 7)):
            d = rng.uniform(0.11, 0.24); i, n = int(t*rate), int(d*rate)
            if i+n >= len(a): break
            x = np.arange(n)/rate; f0 = rng.uniform(120, 190)
            a[i:i+n] += rng.uniform(0.15, 0.7)*np.sin(np.pi*np.arange(n)/n)*sum(np.sin(2*np.pi*f0*k*x)/k for k in (1, 2, 3))/1.6
            t += d+rng.uniform(0.02, 0.06)
        t += rng.uniform(0.35, 0.6)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes((np.clip(a, -1, 1)*32000).astype('<i2').tobytes())
