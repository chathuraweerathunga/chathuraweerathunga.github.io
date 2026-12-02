# Original soundtrack for film.html, synthesised from scratch (no samples).
# Usage: python3 score.py out.wav
import sys
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
import wave

SR = 48000
DUR = 47.0
N = int(SR * DUR)
t = np.arange(N) / SR
L = np.zeros(N); R = np.zeros(N)
rng = np.random.default_rng(7)

def hz(n):  # note name -> Hz
    names = {'C':-9,'C#':-8,'D':-7,'D#':-6,'E':-5,'F':-4,'F#':-3,'G':-2,'G#':-1,'A':0,'A#':1,'B':2}
    return 440 * 2 ** ((names[n[:-1]] + 12 * (int(n[-1]) - 4)) / 12)

def env(a, b, att, rel):
    e = np.zeros(N)
    i0, i1 = int(a * SR), int(b * SR)
    seg = np.arange(i1 - i0) / SR
    e[i0:i1] = np.minimum(1, seg / att) * np.minimum(1, np.maximum(0, (b - a - seg) / rel))
    return e

def add(sig, pan=0.0, gain=1.0):
    global L, R
    L += sig * gain * np.sqrt(0.5 * (1 - pan)); R += sig * gain * np.sqrt(0.5 * (1 + pan))

def lp(x, f, order=2):
    return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x)

def pad(notes, a, b, gain=0.08, att=1.6, rel=1.8, bright=0.35):
    e = env(a, b, att, rel)
    i0, i1 = int(a * SR), int(b * SR)
    for j, n in enumerate(notes):
        f = hz(n)
        for d, pan in ((-0.0035, -0.6), (0.0, 0.0), (0.0035, 0.6)):
            ff = f * (1 + d); s = np.zeros(N); tt = t[i0:i1]
            ph = rng.uniform(0, 6.28)
            for k in range(1, 9):
                if ff * k > 9000: break
                s[i0:i1] += np.sin(2 * np.pi * ff * k * tt + ph * k) / k * np.exp(-k * bright)
            lfo = 1 + 0.12 * np.sin(2 * np.pi * (0.13 + 0.05 * j) * t + j)
            add(s * e * lfo, pan, gain / len(notes))

def bell(n, at, gain=0.12, dec=2.8, pan=0.0):
    f = hz(n); i0 = int(at * SR); tt = np.arange(N - i0) / SR
    mod = np.sin(2 * np.pi * f * 3.5 * tt) * 2.2 * np.exp(-tt * 3)
    s = np.zeros(N); s[i0:] = np.sin(2 * np.pi * f * tt + mod) * np.exp(-tt / dec) * np.minimum(1, tt / 0.004)
    add(s, pan, gain)

def boom(at, gain=0.5, f0=95, f1=36, dec=1.3):
    i0 = int(at * SR); tt = np.arange(N - i0) / SR
    f = f1 + (f0 - f1) * np.exp(-tt * 6)
    s = np.zeros(N); s[i0:] = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / dec) * np.minimum(1, tt / 0.003)
    nz = np.zeros(N); nz[i0:] = lp(rng.standard_normal(N - i0), 2500) * np.exp(-tt / 0.08)
    add(s, 0, gain); add(nz, 0, gain * 0.25)

def pulse(at, gain=0.16):
    boom(at, gain, f0=70, f1=45, dec=0.25)

def riser(a, b, gain=0.12):
    i0, i1 = int(a * SR), int(b * SR); n = i1 - i0; x = np.linspace(0, 1, n)
    nz = rng.standard_normal(n)
    out = np.zeros(n); chunk = 2400
    for c in range(0, n, chunk):  # sweep a low-pass upwards
        fc = 300 + 7000 * x[c] ** 2
        out[c:c + chunk] = lp(nz[c:c + chunk], fc)
    tone = np.sin(2 * np.pi * np.cumsum(220 + 660 * x ** 2) / SR) * 0.3
    s = np.zeros(N); s[i0:i1] = (out + tone) * x ** 2.5
    add(s, -0.2, gain); add(s[::-1] * 0, 0)

def sub(n, a, b, gain=0.12):
    add(np.sin(2 * np.pi * hz(n) * t) * env(a, b, 2.5, 2.0), 0, gain)

# --- arrangement -----------------------------------------------------------
pad(['A2', 'E3', 'B3', 'C4', 'E4'], 0.0, 10.6, gain=0.07, att=3.0)
sub('A1', 0.0, 10.4, 0.10)
bell('E5', 0.5, 0.07, pan=-0.3); bell('C5', 1.7, 0.07, pan=0.3)
for at, n in ((4.0, 'A4'), (5.2, 'C5'), (6.4, 'E5')):
    boom(at, 0.42); bell(n, at, 0.09)
bell('B5', 6.42, 0.05, pan=0.4)
bell('G4', 8.2, 0.07, pan=-0.2); bell('E5', 8.8, 0.06, pan=0.2)

prog = [(['F2', 'C3', 'A3', 'E4', 'G4'], 10.2, 15.6, 'F1'),
        (['C3', 'G3', 'E4', 'D5'], 15.2, 20.6, 'C2'),
        (['G2', 'D3', 'B3', 'A4'], 20.2, 25.6, 'G1')]
for notes, a, b, s in prog:
    pad(notes, a, b, gain=0.085, att=0.9); sub(s, a, b, 0.10); boom(a, 0.32); bell(notes[-1], a + 0.15, 0.07, pan=0.3)
beat = 60 / 90
for k in np.arange(10.2, 25.0, beat): pulse(k, 0.13)

# "And one more thing." near silence, one held high note
add(np.sin(2 * np.pi * hz('E5') * t) * env(25.5, 28.2, 1.2, 1.0), 0, 0.035)
bell('E5', 25.6, 0.05)

pad(['F2', 'C3', 'A3', 'C4', 'E4', 'A4'], 28.0, 33.4, gain=0.085, att=0.8); sub('F1', 28.0, 33.2, 0.10)
boom(28.0, 0.32); bell('A5', 28.15, 0.06, pan=-0.3)
for k in np.arange(28.0, 31.2, beat): pulse(k, 0.13)
riser(30.6, 33.2, 0.16)

# reveal: the big moment
boom(33.2, 0.75, f0=110, f1=32, dec=2.2)
pad(['C2', 'C3', 'G3', 'E4', 'G4', 'C5'], 33.2, 40.2, gain=0.11, att=1.2, bright=0.28)
sub('C1', 33.2, 40.0, 0.14)
for i, n in enumerate(['C5', 'E5', 'G5', 'C6', 'E6']): bell(n, 33.3 + i * 0.12, 0.06, dec=3.5, pan=-0.5 + i * 0.25)
bell('G5', 36.6, 0.06, pan=0.3); bell('C6', 36.75, 0.05, pan=-0.3)  # the name shimmer

pad(['A2', 'E3', 'C4', 'E4'], 39.9, 41.4, gain=0.09, att=0.6, rel=0.8); bell('E5', 39.9, 0.07)
pad(['F2', 'C3', 'A3', 'C4'], 40.8, 42.9, gain=0.09, att=0.6, rel=1.0); bell('A4', 40.8, 0.07)
pad(['C2', 'G2', 'E3', 'G3', 'C4', 'E4'], 42.7, 47.0, gain=0.10, att=0.8, rel=3.2); sub('C1', 42.7, 47.0, 0.12)
boom(42.7, 0.35); bell('G5', 42.8, 0.06); bell('C6', 43.5, 0.05)

# --- reverb, master ----------------------------------------------------------
irt = np.arange(int(SR * 3.2)) / SR
def ir():
    return lp(rng.standard_normal(irt.size), 6000) * np.exp(-irt / 0.75) * 0.025
wl = fftconvolve(L, ir())[:N]; wr = fftconvolve(R, ir())[:N]
L2 = L * 0.78 + wl * 0.55; R2 = R * 0.78 + wr * 0.55
fade = np.minimum(1, np.maximum(0, (DUR - 0.05 - t) / 2.0))
mix = np.stack([L2, R2], 1) * fade[:, None]
mix = np.tanh(mix * 1.6) / np.tanh(1.6)
mix *= 0.89 / np.abs(mix).max()
pcm = (mix * 32767).astype('<i2')
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
