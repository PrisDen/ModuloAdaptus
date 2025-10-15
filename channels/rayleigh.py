import numpy as np


def apply_rayleigh_flat(signal: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Applies flat Rayleigh fading: y = h * x, with h ~ CN(0,1) per-symbol.

    Returns (faded_signal, channel_coeffs).
    """
    h = (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape)) / np.sqrt(2)
    return signal * h, h


def equalize_zero_forcing(received: np.ndarray, h: np.ndarray) -> np.ndarray:
    eps = 1e-12
    return received / (h + eps)


