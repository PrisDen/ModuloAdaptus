import numpy as np


def bits_to_bpsk(bits: np.ndarray) -> np.ndarray:
    return 2 * bits.astype(np.float64) - 1.0


def bpsk_modulate(bits: np.ndarray) -> np.ndarray:
    return bits_to_bpsk(bits)


def bpsk_demodulate(samples: np.ndarray) -> np.ndarray:
    return (samples.real >= 0).astype(np.uint8)


def qpsk_modulate(bits: np.ndarray) -> np.ndarray:
    assert bits.size % 2 == 0
    b = bits.reshape(-1, 2)
    mapping = {
        (0, 0): 1 + 1j,
        (0, 1): -1 + 1j,
        (1, 1): -1 - 1j,
        (1, 0): 1 - 1j,
    }
    syms = np.array([mapping[tuple(pair)] for pair in b], dtype=np.complex128)
    syms /= np.sqrt(2)
    return syms


def qpsk_demodulate(symbols: np.ndarray) -> np.ndarray:
    bits_i = (symbols.real < 0).astype(np.uint8)
    bits_q = (symbols.imag < 0).astype(np.uint8)
    bits = np.vstack([bits_i ^ bits_q ^ 0, bits_q]).T.reshape(-1)
    # Map back to Gray coding
    b0 = (bits[0::2] ^ bits[1::2]).astype(np.uint8)
    b1 = bits[1::2]
    out = np.empty(bits.size, dtype=np.uint8)
    out[0::2] = b0
    out[1::2] = b1
    return out


def qam16_modulate(bits: np.ndarray) -> np.ndarray:
    assert bits.size % 4 == 0
    b = bits.reshape(-1, 4)
    # Gray-coded 16-QAM with levels {-3,-1,1,3}
    def bits_to_level(b1: int, b0: int) -> int:
        return { (0,0):-3, (0,1):-1, (1,1):1, (1,0):3 }[(b1, b0)]

    i = np.array([bits_to_level(B[0], B[1]) for B in b], dtype=np.float64)
    q = np.array([bits_to_level(B[2], B[3]) for B in b], dtype=np.float64)
    syms = i + 1j * q
    syms /= np.sqrt(10)  # unit average power
    return syms


def qam16_demodulate(symbols: np.ndarray) -> np.ndarray:
    s = symbols * np.sqrt(10)
    def level_to_bits(x: float) -> tuple[int, int]:
        # Decision boundaries at -2, 0, 2
        if x < -2:
            return (0, 0)
        if x < 0:
            return (0, 1)
        if x < 2:
            return (1, 1)
        return (1, 0)

    bi = np.vstack([level_to_bits(x) for x in s.real])
    bq = np.vstack([level_to_bits(y) for y in s.imag])
    out = np.empty(2 * bi.size, dtype=np.uint8)
    out[0::4] = bi[:, 0]
    out[1::4] = bi[:, 1]
    out[2::4] = bq[:, 0]
    out[3::4] = bq[:, 1]
    return out


SPECTRAL_EFFICIENCY_BITS_PER_SYM = {
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4,
}


def modulate(scheme: str, bits: np.ndarray) -> np.ndarray:
    if scheme == "BPSK":
        return bpsk_modulate(bits)
    if scheme == "QPSK":
        return qpsk_modulate(bits)
    if scheme == "16QAM":
        return qam16_modulate(bits)
    raise ValueError(f"Unknown scheme {scheme}")


def demodulate(scheme: str, symbols: np.ndarray) -> np.ndarray:
    if scheme == "BPSK":
        return bpsk_demodulate(symbols)
    if scheme == "QPSK":
        return qpsk_demodulate(symbols)
    if scheme == "16QAM":
        return qam16_demodulate(symbols)
    raise ValueError(f"Unknown scheme {scheme}")


