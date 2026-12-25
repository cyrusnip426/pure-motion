"""Original trailer beat, 120 BPM, synthesized from scratch (no samples)."""
import numpy as np, wave
SR = 44100
BPM = 120
B = 60 / BPM                    # one beat = 0.5 s
T = 35.0
N = int(T * SR)
L = np.zeros(N); R = np.zeros(N)
rng = np.random.default_rng(7)

def add(sig, t, gain=1.0, pan=0.0):
    i = int(t * SR); j = min(N, i + len(sig))
    if i >= N: return
    s = sig[:j - i] * gain
    L[i:j] += s * (1 - max(0, pan)); R[i:j] += s * (1 + min(0, pan))

def env(n, a=0.002, d=0.2):
    t = np.arange(n) / SR
    return np.minimum(1, t / a) * np.exp(-t / d)

def kick():
    n = int(0.45 * SR); t = np.arange(n) / SR
    f = 45 + 110 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * env(n, 0.001, 0.16) * 1.0 + np.tanh(np.sin(ph) * 3) * env(n, 0.001, 0.03) * .3

def noise(n): return rng.standard_normal(n)

def hp(x, a=0.95):              # one-pole high-pass
    y = np.zeros_like(x); prev = 0; px = 0
    for k in range(len(x)):
        prev = a * (prev + x[k] - px); px = x[k]; y[k] = prev
    return y

def lp(x, a):                   # one-pole low-pass, a in (0,1): smaller = darker
    y = np.zeros_like(x); p = 0
    for k in range(len(x)):
        p += a * (x[k] - p); y[k] = p
    return y

_hat = hp(noise(int(0.05 * SR)), 0.9) * env(int(0.05 * SR), 0.0005, 0.012)
_ohat = hp(noise(int(0.25 * SR)), 0.9) * env(int(0.25 * SR), 0.0005, 0.07)
_clap = lp(hp(noise(int(0.3 * SR)), 0.8), 0.5) * env(int(0.3 * SR), 0.001, 0.09)
_kick = kick()

def boom(length=2.5):
    n = int(length * SR); t = np.arange(n) / SR
    sub = np.sin(2 * np.pi * (38 + 60 * np.exp(-t * 9)) * t) * np.exp(-t / 0.9)
    crash = lp(noise(n), 0.35) * np.exp(-t / 0.7) * .35
    return sub + crash

def riser(length):
    n = int(length * SR); t = np.arange(n) / SR
    x = noise(n); out = np.zeros(n); p = 0
    for k in range(n):                      # opening low-pass sweep
        a = 0.01 + 0.5 * (t[k] / length) ** 2
        p += a * (x[k] - p); out[k] = p
    return out * (t / length) ** 1.5 * 1.2

def whoosh(length=0.35):
    n = int(length * SR); t = np.arange(n) / SR
    x = noise(n); out = np.zeros(n); p = 0
    for k in range(n):
        a = 0.05 + 0.4 * np.sin(np.pi * t[k] / length)
        p += a * (x[k] - p); out[k] = p
    return out * np.sin(np.pi * t / length) ** 2

def bass_note(freq, length):
    n = int(length * SR); t = np.arange(n) / SR
    saw = 2 * ((t * freq) % 1) - 1
    sq = np.sign(np.sin(2 * np.pi * freq / 2 * t)) * .3
    x = lp(saw + sq, 0.08)
    return np.tanh(x * 2) * env(n, 0.004, length * 0.9)

def pad(freqs, length):
    n = int(length * SR); t = np.arange(n) / SR
    x = sum(np.sin(2 * np.pi * f * t + np.sin(2 * np.pi * 0.3 * t) * .3) for f in freqs) / len(freqs)
    return x * np.minimum(1, t / 0.4) * np.exp(-t / (length * 0.5))

A1, C2, D2, E2, G1, F1 = 55.0, 65.41, 73.42, 82.41, 49.0, 43.65
bass_pat = [A1, A1, C2, A1, G1, G1, D2, E2]          # 8 eighths per bar of 2 beats? (quarter-bar)

def beat_section(t0, t1, kick_on=True, clap_on=True, bass_on=True, gain=1.0):
    t = t0
    k = 0
    while t < t1 - 1e-6:
        beat_in_bar = k % 4
        if kick_on: add(_kick, t, 0.9 * gain)
        if clap_on and beat_in_bar in (1, 3): add(_clap, t, 0.45 * gain, pan=0.1)
        add(_hat, t + B / 2, 0.25 * gain, pan=-0.3)
        add(_ohat, t + B / 2, 0.12 * gain, pan=0.3)
        add(_hat, t, 0.12 * gain, pan=-0.3)
        if bass_on:
            for e in range(2):
                f = bass_pat[(2 * k + e) % len(bass_pat)]
                add(bass_note(f, B / 2 * 0.95), t + e * B / 2, 0.38 * gain)
        t += B; k += 1

# ---- arrangement (seconds) ----
for k in range(6): add(_hat, k * B / 2 + 0.25, 0.15, pan=-0.2)          # 0-3: sparse hats
add(boom(1.0) * .6, 0.5); add(boom(1.0) * .6, 1.5)                        # text hits
add(riser(1.5), 1.5, 0.45)
add(boom(2.0), 3.0, 0.8)                                                   # drop
beat_section(3.0, 9.5)
add(riser(0.5), 9.5, 0.6); add(_hat, 9.5, .2); add(_hat, 9.75, .2)
add(boom(2.6), 10.0, 1.0)                                                  # score reveal
beat_section(10.0, 19.0)
add(pad([110, 164.8, 220], 5.0), 19.0, 0.35)                               # breakdown: why it curves
for tt in (19.5, 20.5, 21.5): add(boom(0.8) * .7, tt)
add(boom(2.2), 22.5, 1.0)                                                  # "= SLICE"
beat_section(22.5, 24.0, kick_on=True, clap_on=False, bass_on=False, gain=0.6)
beat_section(24.0, 30.0)
add(riser(1.0), 29.0, 0.5)
add(boom(4.0), 30.0, 1.1)                                                  # logo
add(pad([110, 138.6, 164.8, 220], 5.0), 30.0, 0.4)
for tt in (5.0, 8.0, 13.0, 19.0, 24.0, 28.0): add(whoosh(), tt - 0.18, 0.5)  # transitions

# soft room reverb
ir_n = int(0.6 * SR); ir = noise(ir_n) * np.exp(-np.arange(ir_n) / SR / 0.18) * 0.02; ir[0] = 1
from numpy.fft import rfft, irfft
def conv(x):
    m = len(x) + ir_n - 1; nfft = 1 << (m - 1).bit_length()
    return irfft(rfft(x, nfft) * rfft(ir, nfft), nfft)[:len(x)]
L2, R2 = conv(L), conv(R)
mix = np.stack([L2, R2], 1)
mix = np.tanh(mix * 0.9)                                   # gentle saturation / limiting
mix *= 0.89 / np.max(np.abs(mix))
fade = int(1.2 * SR); mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
with wave.open("/home/claude/trailer/build/music.wav", "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())
print("ok", mix.shape[0] / SR)
