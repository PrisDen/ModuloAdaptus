from typing import Iterable

import numpy as np

from channels.awgn import add_awgn
from channels.rayleigh import apply_rayleigh_flat, equalize_zero_forcing
from metrics import bit_error_rate
from modulation.digital import demodulate, modulate


ALL_SCHEMES = ["BPSK", "QPSK", "16QAM"]


def simulate_link(
    scheme: str,
    channel_type: str,
    snr_db: float,
    num_bits: int,
    equalize: bool,
    rng: np.random.Generator,
) -> float:
    bits = rng.integers(0, 2, size=num_bits, dtype=np.uint8)
    if scheme == "QPSK":
        pad = (-num_bits) % 2
    elif scheme == "16QAM":
        pad = (-num_bits) % 4
    else:
        pad = 0
    if pad:
        bits = np.concatenate([bits, rng.integers(0, 2, size=pad, dtype=np.uint8)])

    tx = modulate(scheme, bits)

    if channel_type == "awgn":
        rx = add_awgn(tx, snr_db=snr_db, rng=rng)
    elif channel_type == "rayleigh":
        faded, h = apply_rayleigh_flat(tx, rng)
        noisy = add_awgn(faded, snr_db=snr_db, rng=rng)
        rx = equalize_zero_forcing(noisy, h) if equalize else noisy
    else:
        raise ValueError("unknown channel type")

    bits_hat = demodulate(scheme, rx)
    ber = bit_error_rate(bits[: num_bits], bits_hat[: num_bits])
    return ber


def run_ber_sweep(
    channel_type: str,
    snr_db_values: Iterable[float],
    num_bits: int,
    equalize: bool,
    random_seed: int,
):
    rng = np.random.default_rng(random_seed)
    results = {"channel": channel_type, "equalize": equalize, "points": []}
    for snr_db in snr_db_values:
        point = {"snr_db": float(snr_db), "ber": {}}
        for scheme in ALL_SCHEMES:
            ber = simulate_link(scheme, channel_type, float(snr_db), num_bits, equalize, rng)
            point["ber"][scheme] = ber
        results["points"].append(point)
    return results


def adaptive_demo(model, num_trials: int, num_bits: int, equalize: bool, random_seed: int):
    rng = np.random.default_rng(random_seed)
    fixed_accumulator = {scheme: [] for scheme in ALL_SCHEMES}
    adaptive_accumulator = []
    for _ in range(num_trials):
        channel_type = rng.choice(["awgn", "rayleigh"])  # simple mix
        snr_db = float(rng.uniform(-2.0, 20.0))

        # Evaluate fixed schemes
        for scheme in ALL_SCHEMES:
            ber = simulate_link(scheme, channel_type, snr_db, num_bits, equalize, rng)
            fixed_accumulator[scheme].append(ber)

        # Predict adaptive scheme
        feat = {"snr_db": snr_db, "channel": channel_type, "equalize": int(equalize)}
        X = model.transform_features([feat])
        pred_scheme = model.predict(X)[0]
        ber_pred = simulate_link(pred_scheme, channel_type, snr_db, num_bits, equalize, rng)
        adaptive_accumulator.append(ber_pred)

    summary = {
        "adaptive_mean_ber": float(np.mean(adaptive_accumulator)),
        "fixed_mean_ber": {k: float(np.mean(v)) for k, v in fixed_accumulator.items()},
    }
    return summary


def generate_noisy_symbols(
    scheme: str,
    channel_type: str,
    snr_db: float,
    num_symbols: int,
    equalize: bool,
    rng: np.random.Generator,
):
    # Generate bits to make the requested number of symbols
    if scheme == "BPSK":
        num_bits = num_symbols
    elif scheme == "QPSK":
        num_bits = 2 * num_symbols
    elif scheme == "16QAM":
        num_bits = 4 * num_symbols
    else:
        raise ValueError("unknown scheme")
    bits = rng.integers(0, 2, size=num_bits, dtype=np.uint8)
    tx = modulate(scheme, bits)

    if channel_type == "awgn":
        rx = add_awgn(tx, snr_db=snr_db, rng=rng)
    elif channel_type == "rayleigh":
        faded, h = apply_rayleigh_flat(tx, rng)
        noisy = add_awgn(faded, snr_db=snr_db, rng=rng)
        rx = equalize_zero_forcing(noisy, h) if equalize else noisy
    else:
        raise ValueError("unknown channel type")
    return tx, rx


def generate_eye_samples(
    scheme: str,
    channel_type: str,
    snr_db: float,
    num_symbols: int,
    samples_per_symbol: int,
    equalize: bool,
    rng: np.random.Generator,
):
    # Create oversampled baseband by repeating each symbol samples_per_symbol times
    tx_syms_bits = 1 if scheme == "BPSK" else 2 if scheme == "QPSK" else 4
    bits = rng.integers(0, 2, size=num_symbols * tx_syms_bits, dtype=np.uint8)
    tx_symbols = modulate(scheme, bits)
    tx = np.repeat(tx_symbols, samples_per_symbol)

    if channel_type == "awgn":
        rx = add_awgn(tx, snr_db=snr_db, rng=rng)
    elif channel_type == "rayleigh":
        faded, h = apply_rayleigh_flat(tx, rng)
        noisy = add_awgn(faded, snr_db=snr_db, rng=rng)
        rx = equalize_zero_forcing(noisy, h) if equalize else noisy
    else:
        raise ValueError("unknown channel type")
    return tx, rx


