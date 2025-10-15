from typing import Tuple

import numpy as np
from scipy.signal import butter, filtfilt, hilbert


def _lowpass(signal: np.ndarray, cutoff_hz: float, fs: float, order: int = 5) -> np.ndarray:
    nyq = 0.5 * fs
    norm = cutoff_hz / nyq
    b, a = butter(order, norm, btype="low", analog=False)
    return filtfilt(b, a, signal)


def am_modulate(message: np.ndarray, carrier_freq_hz: float, fs: float, modulation_index: float = 0.8) -> np.ndarray:
    n = np.arange(message.size)
    carrier = np.cos(2 * np.pi * carrier_freq_hz * n / fs)
    s = (1.0 + modulation_index * message) * carrier
    return s


def am_demodulate_envelope(signal: np.ndarray, fs: float, modulation_index: float, lpf_cutoff_hz: float) -> np.ndarray:
    analytic = hilbert(signal)
    envelope = np.abs(analytic)
    m_hat = (envelope - 1.0) / max(modulation_index, 1e-9)
    m_hat = _lowpass(m_hat, cutoff_hz=lpf_cutoff_hz, fs=fs, order=5)
    return np.clip(m_hat, -1.0, 1.0)


def fm_modulate(message: np.ndarray, carrier_freq_hz: float, fs: float, kf: float = 5.0) -> np.ndarray:
    # Normalize message to [-1,1] for deviation
    msg = np.clip(message, -1.0, 1.0)
    phase = 2 * np.pi * carrier_freq_hz * np.arange(msg.size) / fs
    phase += 2 * np.pi * kf * np.cumsum(msg) / fs
    return np.cos(phase)


def fm_demodulate(signal: np.ndarray, carrier_freq_hz: float, fs: float, kf: float, lpf_cutoff_hz: float) -> np.ndarray:
    analytic = hilbert(signal)
    phase = np.unwrap(np.angle(analytic))
    inst_freq = np.diff(phase, prepend=phase[0]) * fs / (2 * np.pi)
    msg_hat = (inst_freq - carrier_freq_hz) / max(kf, 1e-9)
    msg_hat = _lowpass(msg_hat, cutoff_hz=lpf_cutoff_hz, fs=fs, order=5)
    return np.clip(msg_hat, -1.0, 1.0)


def generate_message(num_samples: int, fs: float, tone_hz: float | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    if tone_hz is not None:
        n = np.arange(num_samples)
        return 0.7 * np.sin(2 * np.pi * tone_hz * n / fs)
    # Lowpass filtered noise message
    raw = rng.standard_normal(num_samples)
    msg = _lowpass(raw, cutoff_hz=min(0.05 * fs, 0.5 * fs - 1), fs=fs, order=3)
    msg = msg / (np.max(np.abs(msg)) + 1e-9)
    return 0.8 * msg


