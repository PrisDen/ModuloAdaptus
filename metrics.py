import numpy as np

from modulation.digital import SPECTRAL_EFFICIENCY_BITS_PER_SYM


def bit_error_rate(bits_tx: np.ndarray, bits_rx: np.ndarray) -> float:
    assert bits_tx.shape == bits_rx.shape
    if bits_tx.size == 0:
        return 0.0
    return float(np.count_nonzero(bits_tx != bits_rx)) / float(bits_tx.size)


def spectral_efficiency_bits_per_symbol(scheme: str) -> int:
    return SPECTRAL_EFFICIENCY_BITS_PER_SYM[scheme]


def eye_diagram(signal: np.ndarray, samples_per_symbol: int, num_traces: int | None = None) -> np.ndarray:
    """Return stacked symbol-length slices for plotting an eye diagram.

    The result is a 2D array of shape (num_segments, samples_per_symbol).
    """
    if samples_per_symbol <= 0:
        raise ValueError("samples_per_symbol must be positive")
    total = (signal.size // samples_per_symbol) * samples_per_symbol
    if total == 0:
        return np.empty((0, samples_per_symbol), dtype=signal.dtype)
    sig = signal[:total]
    segments = sig.reshape(-1, samples_per_symbol)
    if num_traces is not None:
        num_traces = int(num_traces)
        if num_traces < segments.shape[0]:
            segments = segments[:num_traces]
    return segments


