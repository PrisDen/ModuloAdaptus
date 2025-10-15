from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from sims import ALL_SCHEMES, simulate_link


@dataclass
class DataPoint:
    snr_db: float
    channel: str
    equalize: int
    best_scheme: str


def evaluate_best_scheme(snr_db: float, channel: str, equalize: bool, num_bits: int, rng: np.random.Generator) -> str:
    bers = {s: simulate_link(s, channel, snr_db, num_bits, equalize, rng) for s in ALL_SCHEMES}
    # Choose scheme with min BER; break ties by higher spectral efficiency implicitly by min index ordering
    best = min(bers.items(), key=lambda kv: (kv[1], -["BPSK", "QPSK", "16QAM"].index(kv[0])))
    return best[0]


def build_dataset(
    num_bits: int,
    snr_start: float,
    snr_stop: float,
    snr_step: float,
    equalize: bool,
    random_seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    rows: List[dict] = []
    snrs = np.arange(snr_start, snr_stop + 1e-9, snr_step)
    for channel in ["awgn", "rayleigh"]:
        for snr_db in snrs:
            best = evaluate_best_scheme(float(snr_db), channel, equalize, num_bits, rng)
            rows.append({
                "snr_db": float(snr_db),
                "channel": channel,
                "equalize": int(equalize),
                "best_scheme": best,
            })
    return pd.DataFrame(rows)


