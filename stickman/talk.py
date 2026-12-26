"""Syllable-driven mouth track from a WAV (same method as the approved engine)."""
import wave, numpy as np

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
