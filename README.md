# ModuloAdaptus: Adapted Modulation via ML

A comparative study and ML-based adaptive selection of modulation schemes under noisy wireless channels (AWGN, Rayleigh). The system simulates BPSK/QPSK/16QAM (plus AM/FM for visuals), measures BER, builds a labeled dataset, trains a RandomForest to predict the best scheme for given conditions, and demonstrates adaptive switching.

## Features
- BER vs SNR sweeps for AWGN and Rayleigh (with optional equalization)
- Constellation and eye diagram plots
- Dataset generation and RandomForest training
- Adaptive demo comparing ML selection against fixed schemes
- One-shot bulk figure export for presentations

## Quickstart
```bash
# 1) Setup
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 2) Sweeps (for BER plots)
python main.py sweep --channel awgn --snr_start 0 --snr_stop 20 --snr_step 2 --num_bits 100000 --out sweep_awgn.json
python main.py sweep --channel rayleigh --snr_start 0 --snr_stop 20 --snr_step 2 --num_bits 100000 --out sweep_rayleigh.json
python main.py sweep --channel rayleigh --equalize --snr_start 0 --snr_stop 20 --snr_step 2 --num_bits 100000 --out sweep_rayleigh_eq.json

# 3) Dataset + train
python main.py dataset --equalize --snr_start 0 --snr_stop 20 --snr_step 2 --num_bits 50000 --out dataset.csv
python main.py train --dataset dataset.csv --model_out model.joblib

# 4) Export all figures
python main.py export-all --out_dir figures --model model.joblib --sweeps sweep_awgn.json sweep_rayleigh.json sweep_rayleigh_eq.json

# 5) Predict best scheme
python main.py predict --snr_db 12 --channel rayleigh --equalize --model model.joblib
```

## Commands
- `sweep` – BER sweeps; outputs JSON
- `dataset` – build labeled dataset CSV
- `train` – train RandomForest; outputs `model.joblib`
- `demo` – adaptive vs fixed summary (JSON)
- `plot-ber` – plot BER curves
- `plot-const` – constellation snapshot
- `plot-eye` – eye diagram
- `plot-importances` – RF feature importances
- `export-all` – generate standard figures to a folder
- `predict` – print recommended modulation scheme

## Notes
- Channels: AWGN, Rayleigh flat fading; optional zero-forcing equalization.
- Modulations: BPSK, QPSK, 16QAM (AM/FM included for visualization).
- Future: frequency-selective fading, Doppler, FEC coding, pulse shaping.

## License
MIT
