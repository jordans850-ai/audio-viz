"""Tileable fractal noise, precomputed once so shaders pay one texture fetch per lookup."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=4)
def fractal_noise(size: int = 1024, beta: float = 1.75, seed: int = 11) -> np.ndarray:
    """1/f^beta noise by random-phase synthesis, contrast-shaped to 0..1. Tiles by construction."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    amp = f ** -beta
    amp[0, 0] = 0
    amp[f < 1.5 / size] *= .5          # tame the largest blobs so the tiling isn't obvious
    n = np.fft.irfft2(amp * np.exp(2j * np.pi * rng.random(f.shape)), s=(size, size))
    n /= n.std()
    return (.5 + .5 * np.tanh(n * .62)).astype(np.float32)
