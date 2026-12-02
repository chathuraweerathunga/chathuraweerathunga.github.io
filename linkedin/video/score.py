# Original cinematic soundtrack for film.html, synthesised from scratch (no samples).
# Strings, felt piano, low brass, taiko, reverse swells and a hall reverb.
# Usage: python3 score.py out.wav
import sys, wave
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt

SR = 48000
DUR = 47.0
N = int(SR * DUR)
t = np.arange(N) / SR
rng = np.random.default_rng(11)
# separate busses so each gets its own amount of reverb
BUS = {k: np.zeros((N, 2)) for k in ('str', 'pno', 'drm', 'fx', 'low')}

def hz(n):
    o = {'C':-9,'C#':-8,'D':-7,'D#':-6,'E':-5,'F':-4,'F#':-3,'G':-2,'G#':-1,'A':0,'A#':1,'B':2}
    return 440 * 2 ** ((o[n[:-1]] + 12 * (int(n[-1]) - 4)) / 12)

def filt(x, f, kind='low', order=2):
    return sosfilt(butter(order, f, kind, fs=SR, output='sos'), x, axis=0)

def put(bus, sig, i0, pan=0.0, gain=1.0):
    n = min(len(sig), N - i0)
    BUS[bus][i0:i0 + n, 0] += sig[:n] * gain * np.sqrt(0.5 * (1 - pan))
    BUS[bus][i0:i0 + n, 1] += sig[:n] * gain * np.sqrt(0.5 * (1 + pan))

def shape(n, att, rel, curve=2.0):
    x = np.arange(n) / SR; d = n / SR
    a = np.clip(x / att, 0, 1) ** curve
    r = np.clip((d - x) / rel, 0, 1) ** 1.5
    return a * r

# ---------- instruments ----------
def strings(notes, a, b, gain=0.1, att=1.8, rel=2.2, cutoff=2400, vib=0.0035):
    """Ensemble strings: several detuned bowed voices per note, slow vibrato, warm low-pass."""
    i0 = int(a * SR); n = int((b - a + rel) * SR); x = np.arange(n) / SR
    env = shape(n, att, rel)
    for j, nm in enumerate(notes):
        f0 = hz(nm)
        for v in range(5):
            det = 1 + (v - 2) * 0.0028 + rng.normal(0, 0.0006)
            rate = 4.6 + rng.uniform(-0.6, 0.6)
            vd = vib * np.clip(x / 1.5, 0, 1)
            f = f0 * det * (1 + vd * np.sin(2 * np.pi * rate * x + rng.uniform(0, 6.3)))
            ph = 2 * np.pi * np.cumsum(f) / SR + rng.uniform(0, 6.3)
            s = np.zeros(n)
            kmax = int(min(cutoff * 1.6, 7000) / f0)
            for k in range(1, max(2, kmax)):
                s += np.sin(k * ph) / k
            s = filt(s, cutoff, order=2)
            bow = 1 + 0.06 * np.sin(2 * np.pi * rng.uniform(0.2, 0.5) * x)
            put('str', s * env * bow, i0, pan=(v - 2) * 0.32 * (1 if j % 2 else -1), gain=gain / len(notes) / 2.4)

def piano(nm, at, vel=0.5, pan=0.0, sustain=4.0):
    """Felt piano: slightly inharmonic partials with their own decays, soft hammer."""
    f0 = hz(nm); i0 = int(at * SR); n = int(sustain * 1.6 * SR); x = np.arange(n) / SR
    s = np.zeros(n); B = 0.00035
    for k in range(1, 11):
        fk = k * f0 * np.sqrt(1 + B * k * k)
        if fk > 6000: break
        amp = (1 / k ** 1.6) * (0.55 + 0.45 * vel) ** (k * 0.5)
        tau = sustain / (k ** 0.8)
        for d in (-0.4, 0.4):  # two strings per note, slow beating
            s += amp * 0.5 * np.sin(2 * np.pi * (fk + d * k * 0.15) * x + rng.uniform(0, 6.3)) * np.exp(-x / tau)
    s *= np.clip(x / 0.006, 0, 1)
    ham = filt(rng.standard_normal(n), 1200) * np.exp(-x / 0.012) * 0.15
    s = filt(s + ham, 1800 + 2500 * vel)
    put('pno', s * vel, i0, pan, 0.22)

def taiko(at, vel=1.0, pan=0.0, pitch=1.0):
    i0 = int(at * SR); n = int(1.6 * SR); x = np.arange(n) / SR
    f = (64 + 100 * np.exp(-x * 22)) * pitch
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x / 0.42)
    skin = filt(filt(rng.standard_normal(n), 180, 'high'), 900) * np.exp(-x / 0.05) * 0.6
    s = np.tanh((body + skin) * 1.6) * np.clip(x / 0.002, 0, 1)
    put('drm', s, i0, pan, 0.33 * vel)

def boom(at, gain=0.6, dec=2.5):
    """Deep cinematic impact: sub drop plus a dark noise thud."""
    i0 = int(at * SR); n = int((dec * 2.2) * SR); x = np.arange(n) / SR
    f = 30 + 70 * np.exp(-x * 7)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x / dec)
    thud = filt(rng.standard_normal(n), 400) * np.exp(-x / 0.18) * 0.8
    put('low', np.tanh((sub + thud) * 1.3) * np.clip(x / 0.003, 0, 1), i0, 0, gain * 0.6)

def braam(notes, at, gain=0.25, dec=4.5):
    """Low brass blast with an opening then closing filter."""
    i0 = int(at * SR); n = int(dec * 1.5 * SR); x = np.arange(n) / SR
    s = np.zeros(n)
    for nm in notes:
        f0 = hz(nm)
        for v in range(3):
            ph = 2 * np.pi * f0 * (1 + (v - 1) * 0.004) * x + rng.uniform(0, 6.3)
            for k in range(1, int(5000 / f0)):
                s += np.sin(k * ph) / k
    env = np.clip(x / 0.12, 0, 1) * np.exp(-x / dec)
    out = np.zeros(n); c = 256; zi = np.zeros((1, 2))
    for i in range(0, n, c):  # filter sweep, state carried so there are no clicks
        tt = i / SR; fc = 180 + 1700 * np.exp(-((tt - 0.45) ** 2) / 0.35)
        sos = butter(2, fc, 'low', fs=SR, output='sos')
        out[i:i + c], zi = sosfilt(sos, s[i:i + c], zi=zi)
    put('str', np.tanh(out * env * 0.5), i0, 0, gain)

def swell(end, length=1.8, gain=0.18):
    """Reverse cymbal into a hit."""
    n = int(length * SR); x = np.linspace(0, 1, n)
    nz = filt(filt(rng.standard_normal((n, 2)), 600, 'high'), 7000)
    s = nz * (x ** 3 * np.clip((1 - x) * n / (0.012 * SR), 0, 1))[:, None]
    i0 = int((end - length) * SR)
    BUS['fx'][i0:i0 + n] += s * gain

def riser(a, b, gain=0.12):
    i0, i1 = int(a * SR), int(b * SR); n = i1 - i0; x = np.linspace(0, 1, n)
    f = 110 * 2 ** (x * 2.5)
    s = np.zeros(n)
    for d in (-0.006, 0, 0.006):
        ph = 2 * np.pi * np.cumsum(f * (1 + d)) / SR
        for k in range(1, 6): s += np.sin(k * ph) / k
    s = filt(s, 2500) * x ** 2 * np.clip((1 - x) * n / (0.012 * SR), 0, 1)
    put('fx', s, i0, 0, gain)

def drone(nm, a, b, gain=0.12):
    i0 = int(a * SR); n = int((b - a) * SR); x = np.arange(n) / SR
    f = hz(nm)
    s = np.sin(2 * np.pi * f * x) + 0.3 * np.sin(2 * np.pi * 2 * f * x)
    put('low', s * shape(n, 2.5, 2.0, 1.0), i0, 0, gain * 0.55)

# ---------- arrangement ----------
# I. Opening: piano alone, then strings breathe in (A minor)
for at, nm, v in ((0.35, 'A3', .45), (0.95, 'E4', .38), (1.55, 'B4', .34), (2.15, 'C5', .40),
                  (2.9, 'E5', .32), (3.35, 'B4', .28)):
    piano(nm, at, v, pan=-0.2 + 0.1 * (at % 3))
strings(['A2', 'E3', 'C4', 'E4'], 0.6, 4.0, gain=0.09, att=2.8, rel=0.8, cutoff=1500)
drone('A1', 0.0, 4.2, 0.08)

# II. Simple. Powerful. Human. Three hits, building
swell(4.0, 1.4, 0.14)
for at, ch, v in ((4.0, ['A2', 'E3', 'A3', 'C4'], .8), (5.2, ['F2', 'C3', 'A3', 'C4'], .9), (6.4, ['C3', 'G3', 'C4', 'E4', 'G4'], 1.0)):
    taiko(at, v); taiko(at + 0.01, v * .6, pan=.3, pitch=.75); boom(at, 0.35 * v, 1.4)
    strings(ch, at, at + 1.05, gain=0.12 * v, att=0.08, rel=0.6, cutoff=2600)
    piano(ch[-1][:-1] + str(int(ch[-1][-1]) + 1), at, 0.55)
strings(['C3', 'G3', 'E4', 'G4', 'C5'], 6.4, 8.0, gain=0.10, att=0.2, rel=1.0, cutoff=3000)

# III. Four products. One belief.
piano('G4', 8.2, 0.4); piano('E4', 8.8, 0.35); piano('C4', 9.4, 0.32)
strings(['C3', 'E3', 'G3', 'D4'], 8.0, 10.2, gain=0.07, att=1.0, rel=0.6, cutoff=1400)
swell(10.2, 1.8, 0.16)

# IV. Products: strings carry the harmony, taiko ostinato drives
prog = [(['F2', 'C3', 'A3', 'C4', 'E4', 'G4'], 10.2, 15.2, 'F1'),
        (['C2', 'G2', 'E3', 'G3', 'C4', 'D4'], 15.2, 20.2, 'C1'),
        (['G2', 'D3', 'B3', 'D4', 'A4'], 20.2, 25.2, 'G1')]
for i, (ch, a, b, root) in enumerate(prog):
    strings(ch, a, b, gain=0.13 + 0.015 * i, att=0.7, rel=1.4, cutoff=2600 + 400 * i)
    drone(root, a, b, 0.10)
    strings([n[:-1] + str(int(n[-1]) + 1) for n in ch[-2:]], a + 0.5, b, gain=0.045 + 0.01 * i, att=1.5, rel=1.4, cutoff=6500, vib=0.005)
    boom(a, 0.42, 2.0)
    for k, nm in enumerate(ch[-3:]):  # a short rising piano motif per product
        piano(nm[:-1] + str(int(nm[-1]) + 1), a + 0.25 + k * 0.33, 0.42, pan=-0.3 + 0.3 * k)
beat = 60 / 90
for a, b in ((10.2, 25.0),):
    for j, k in enumerate(np.arange(a, b, beat / 2)):
        step = j % 8
        if step in (0, 3, 6):
            taiko(k, 0.8 if step == 0 else 0.5, pan=(-0.25, 0, 0.25)[step % 3], pitch=1.0 if step == 0 else 1.25)
        elif step == 7:
            taiko(k, 0.3, pan=0.3, pitch=1.5)
# build into the pause
for j in range(8): taiko(24.0 + j * beat / 4, 0.25 + j * 0.07, pitch=1.3)

# V. "And one more thing." Everything drops away
piano('E5', 25.6, 0.22, sustain=5.0); piano('A4', 25.62, 0.14, sustain=5.0)
strings(['E5'], 25.6, 27.8, gain=0.035, att=1.2, rel=0.8, cutoff=3000)

# VI. Lankaveya: warm and wide
strings(['F2', 'C3', 'A3', 'C4', 'E4', 'A4'], 28.0, 33.2, gain=0.15, att=0.6, rel=0.4, cutoff=3000)
drone('F1', 28.0, 33.2, 0.10); boom(28.0, 0.42, 2.0)
strings(['C6', 'E6', 'A6'], 28.4, 33.2, gain=0.05, att=1.5, rel=0.4, cutoff=7000, vib=0.005)
for k, nm in enumerate(['A5', 'C6', 'E6']): piano(nm, 28.25 + k * 0.33, 0.38)
for j, k in enumerate(np.arange(28.0, 30.8, beat / 2)):
    if j % 8 in (0, 3, 6): taiko(k, 0.8 if j % 8 == 0 else 0.5, pitch=1.0 if j % 8 == 0 else 1.25)
for j in range(12): taiko(30.8 + j * beat / 4, 0.25 + j * 0.06, pitch=1.2 + j * 0.02)  # roll
riser(30.4, 33.2, 0.10); swell(33.2, 2.4, 0.15)

# VII. The reveal: braam, impact, full orchestra in C major
boom(33.2, 0.85, 3.2)
braam(['C1', 'C2', 'G2'], 33.2, 0.22)
taiko(33.2, 1.0); taiko(33.21, 0.8, pan=-.4, pitch=.7); taiko(33.22, 0.8, pan=.4, pitch=.8)
strings(['C2', 'C3', 'G3', 'E4', 'G4', 'C5', 'E5'], 33.3, 39.8, gain=0.20, att=1.4, rel=1.2, cutoff=3800)
drone('C1', 33.2, 39.8, 0.13)
strings(['G5', 'C6', 'E6'], 33.8, 39.8, gain=0.07, att=2.2, rel=1.2, cutoff=7000, vib=0.005)
for k, nm in enumerate(['C5', 'G5', 'E5', 'C6']): piano(nm, 35.4 + k * 0.4, 0.42, pan=-0.3 + 0.2 * k, sustain=5)

# VIII. Make it simple. Make it matter.
strings(['A2', 'E3', 'C4', 'E4', 'A4'], 39.9, 41.0, gain=0.13, att=0.5, rel=0.6, cutoff=2600)
piano('E5', 39.9, 0.45); piano('A4', 39.92, 0.35)
strings(['F2', 'C3', 'A3', 'C4', 'F4'], 40.8, 42.7, gain=0.14, att=0.5, rel=0.8, cutoff=2800)
piano('A5', 40.8, 0.45); piano('C5', 40.82, 0.35)
swell(42.7, 1.6, 0.14)

# IX. Resolution
boom(42.7, 0.5, 3.0); taiko(42.7, 0.8)
strings(['C2', 'G2', 'E3', 'G3', 'C4', 'E4', 'G4'], 42.7, 45.5, gain=0.17, att=0.6, rel=2.4, cutoff=3200)
drone('C1', 42.7, 47.0, 0.11)
strings(['E5', 'G5', 'C6'], 43.0, 45.5, gain=0.05, att=1.4, rel=2.4, cutoff=7000, vib=0.005)
for k, nm in enumerate(['G4', 'C5', 'E5', 'G5']): piano(nm, 43.2 + k * 0.45, 0.4 - 0.04 * k, sustain=5)

# ---------- mix ----------
def hall(seconds=4.6, decay=1.35, predelay=0.028, tone=5200):
    n = int(seconds * SR); x = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-x / decay)[:, None]
    ir = filt(ir, tone) * np.clip(x / 0.02, 0, 1)[:, None]
    ir = np.vstack([np.zeros((int(predelay * SR), 2)), ir])
    return ir / np.sqrt((ir ** 2).sum(0))

IR = hall()
def verb(x):
    return np.stack([fftconvolve(x[:, 0], IR[:, 0])[:N], fftconvolve(x[:, 1], IR[:, 1])[:N]], 1)

wet = {'str': 0.55, 'pno': 0.75, 'drm': 0.35, 'fx': 0.5, 'low': 0.12}
dry = {'str': 0.85, 'pno': 0.8, 'drm': 0.9, 'fx': 0.7, 'low': 0.5}
# the Jobs pause: everything but the piano cuts away for "And one more thing."
duck = 1 - 0.9 * np.clip((t - 25.25) / 0.25, 0, 1) * np.clip((27.95 - t) / 0.15, 0, 1)
mix = np.zeros((N, 2))
for k, x in BUS.items():
    y = x * dry[k] + verb(x) * wet[k] * 1.6
    mix += y * (duck[:, None] if k != 'pno' else 1)
mix = filt(mix, 32, 'high', order=2)              # clean up rumble below the sub
mix = mix + 0.6 * filt(mix, 1800, 'high')         # presence and air
fade = np.clip((DUR - 0.05 - t) / 2.2, 0, 1) * np.clip(t / 0.2, 0, 1)
mix *= fade[:, None]
mix /= np.abs(mix).max()
mix = np.tanh(mix * 1.8) / np.tanh(1.8)           # gentle glue
mix *= 0.90 / np.abs(mix).max()
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype('<i2').tobytes())
