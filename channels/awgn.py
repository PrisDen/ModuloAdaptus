import numpy as np


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = power / snr_linear
    if np.iscomplexobj(signal):
        noise = (np.sqrt(noise_power / 2) * (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape)))
    else:
        noise = np.sqrt(noise_power) * rng.standard_normal(signal.shape)
    return signal + noise


