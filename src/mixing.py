"""Deterministic noise mixing at a target SNR (review Eq. 1, active-event power)."""
import functools, zlib
import numpy as np, librosa

SR = 16000

@functools.lru_cache(maxsize=1024)
def load(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)

def rng_for(*keys) -> np.random.Generator:
    """Same keys -> same noise file/offset, so every system sees identical mixtures."""
    return np.random.default_rng(zlib.crc32("|".join(map(str, keys)).encode()))

def active_power(x: np.ndarray, top_db: float = 40.0):
    """Mean power over non-silent regions (ESC clips contain silence padding)."""
    iv = librosa.effects.split(x, top_db=top_db)
    seg = np.concatenate([x[a:b] for a, b in iv]) if len(iv) else x
    return float(np.mean(seg ** 2)), len(seg) / len(x)

def noise_segment(files, n: int, rng: np.random.Generator) -> np.ndarray:
    """n samples of noise: random file, random offset if long, else concatenate files."""
    i, parts, total = int(rng.integers(len(files))), [], 0
    while total < n:
        y = load(files[i % len(files)])
        if len(y) >= n - total:
            off = int(rng.integers(len(y) - (n - total) + 1))
            y = y[off: off + n - total]
        parts.append(y); total += len(y); i += 1
    return np.concatenate(parts)[:n]

def mix(s: np.ndarray, noise: np.ndarray, snr_db: float):
    """Return mixture, scaled noise. Uniform anti-clip gain keeps the SNR unchanged."""
    ps, _ = active_power(s)
    pn = float(np.mean(noise ** 2)) + 1e-12
    a = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    m = s + a * noise
    g = min(1.0, 0.99 / (np.abs(m).max() + 1e-12))
    return (g * m).astype(np.float32), (g * a * noise).astype(np.float32), g

def measured_snr(s_scaled: np.ndarray, n_scaled: np.ndarray) -> float:
    ps, _ = active_power(s_scaled)
    return 10 * np.log10(ps / (np.mean(n_scaled ** 2) + 1e-12))
