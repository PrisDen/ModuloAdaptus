from pathlib import Path
from typing import Dict, List

import joblib
import json
import matplotlib.pyplot as plt
import numpy as np

from metrics import eye_diagram
from sims import ALL_SCHEMES, generate_eye_samples, generate_noisy_symbols


def plot_ber_curves(results_files: List[Path], out_png: Path | None = None):
    plt.figure(figsize=(7, 5))
    for path in results_files:
        data = json.loads(Path(path).read_text())
        snrs = [p["snr_db"] for p in data["points"]]
        for scheme in ALL_SCHEMES:
            bers = [p["ber"][scheme] for p in data["points"]]
            label = f"{scheme} ({data['channel']}{' EQ' if data.get('equalize') else ''})"
            plt.semilogy(snrs, bers, marker='o', label=label)
    plt.grid(True, which='both')
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.legend()
    if out_png:
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
    else:
        plt.show()


def plot_constellation(scheme: str, channel: str, snr_db: float, num_symbols: int = 2000, equalize: bool = False, out_png: Path | None = None):
    rng = np.random.default_rng(0)
    tx, rx = generate_noisy_symbols(scheme, channel, snr_db, num_symbols, equalize, rng)
    plt.figure(figsize=(5, 5))
    plt.scatter(rx.real, rx.imag, s=5, alpha=0.4, label='Received')
    if np.iscomplexobj(tx):
        plt.scatter(tx.real, tx.imag, s=5, alpha=0.4, label='Tx')
    plt.axhline(0, color='gray', lw=0.5)
    plt.axvline(0, color='gray', lw=0.5)
    plt.title(f"Constellation {scheme} | {channel} | SNR={snr_db} dB")
    plt.xlabel("In-phase")
    plt.ylabel("Quadrature")
    plt.legend()
    if out_png:
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
    else:
        plt.show()


def plot_eye(scheme: str, channel: str, snr_db: float, samples_per_symbol: int = 8, num_symbols: int = 500, equalize: bool = False, out_png: Path | None = None):
    rng = np.random.default_rng(1)
    tx, rx = generate_eye_samples(scheme, channel, snr_db, num_symbols, samples_per_symbol, equalize, rng)
    segments = eye_diagram(np.real(rx), samples_per_symbol, num_traces=200)
    plt.figure(figsize=(7, 4))
    plt.plot(segments.T, color='tab:blue', alpha=0.1)
    plt.title(f"Eye Diagram {scheme} | {channel} | SNR={snr_db} dB")
    plt.xlabel("Sample within symbol")
    plt.ylabel("Amplitude")
    if out_png:
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
    else:
        plt.show()


def plot_feature_importances(model_path: Path, out_png: Path | None = None):
    wrapped = joblib.load(model_path)
    importances = wrapped.model.feature_importances_
    cols = wrapped.feature_columns
    order = np.argsort(importances)[::-1]
    plt.figure(figsize=(7, 4))
    plt.bar([cols[i] for i in order], [importances[i] for i in order])
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Importance")
    plt.title("Feature Importances (RandomForest)")
    plt.tight_layout()
    if out_png:
        plt.savefig(out_png, dpi=150)
    else:
        plt.show()


def export_all_figures(
    out_dir: Path,
    sweep_files: List[Path] | None = None,
    model_path: Path | None = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    # BER curves: if not provided, look for common filenames
    if not sweep_files:
        candidates = [Path("sweep_awgn.json"), Path("sweep_rayleigh.json"), Path("sweep_rayleigh_eq.json")]
        sweep_files = [p for p in candidates if p.exists()]
    if sweep_files:
        plot_ber_curves(sweep_files, out_dir / "ber_all.png")

    # Constellations: a few representative scenarios
    plot_constellation("QPSK", "awgn", 10, 4000, False, out_dir / "const_qpsk_awgn_10dB.png")
    plot_constellation("16QAM", "rayleigh", 15, 4000, False, out_dir / "const_16qam_rayleigh_15dB.png")
    plot_constellation("16QAM", "rayleigh", 15, 4000, True, out_dir / "const_16qam_rayleigh_eq_15dB.png")

    # Eye diagrams
    plot_eye("BPSK", "awgn", 8, 8, 800, False, out_dir / "eye_bpsk_awgn_8dB.png")
    plot_eye("QPSK", "rayleigh", 8, 8, 800, False, out_dir / "eye_qpsk_rayleigh_8dB.png")
    plot_eye("QPSK", "rayleigh", 8, 8, 800, True, out_dir / "eye_qpsk_rayleigh_eq_8dB.png")

    # Feature importances if model provided
    if model_path and Path(model_path).exists():
        plot_feature_importances(model_path, out_dir / "rf_feature_importances.png")


