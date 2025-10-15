import argparse
import json
from pathlib import Path

import numpy as np

from dataset import build_dataset
from ml_model import train_and_save_model, load_model
from sims import run_ber_sweep, adaptive_demo
from plotting import plot_ber_curves, plot_constellation, plot_eye, plot_feature_importances, export_all_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Comparative Study and ML-based Adaptive Selection of Modulation Schemes",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # BER sweeps
    p_sweep = sub.add_parser("sweep", help="Run BER sweeps across SNR for given channel")
    p_sweep.add_argument("--channel", choices=["awgn", "rayleigh"], default="awgn")
    p_sweep.add_argument("--snr_start", type=float, default=-2.0)
    p_sweep.add_argument("--snr_stop", type=float, default=20.0)
    p_sweep.add_argument("--snr_step", type=float, default=2.0)
    p_sweep.add_argument("--num_bits", type=int, default=100_000)
    p_sweep.add_argument("--equalize", action="store_true", help="Equalize Rayleigh channel")
    p_sweep.add_argument("--out", type=Path, default=Path("results_sweep.json"))

    # Dataset
    p_ds = sub.add_parser("dataset", help="Generate labeled dataset for ML")
    p_ds.add_argument("--out", type=Path, default=Path("dataset.csv"))
    p_ds.add_argument("--num_bits", type=int, default=50_000)
    p_ds.add_argument("--snr_start", type=float, default=-2.0)
    p_ds.add_argument("--snr_stop", type=float, default=20.0)
    p_ds.add_argument("--snr_step", type=float, default=2.0)
    p_ds.add_argument("--equalize", action="store_true")

    # Train
    p_train = sub.add_parser("train", help="Train ML model")
    p_train.add_argument("--dataset", type=Path, default=Path("dataset.csv"))
    p_train.add_argument("--model_out", type=Path, default=Path("model.joblib"))

    # Demo adaptive
    p_demo = sub.add_parser("demo", help="Run adaptive selection demo vs fixed schemes")
    p_demo.add_argument("--num_trials", type=int, default=50)
    p_demo.add_argument("--num_bits", type=int, default=20_000)
    p_demo.add_argument("--equalize", action="store_true")
    p_demo.add_argument("--model", type=Path, default=Path("model.joblib"))

    # Predict best modulation scheme for given conditions
    p_pred = sub.add_parser("predict", help="Predict best modulation scheme for given conditions")
    p_pred.add_argument("--snr_db", type=float, required=True)
    p_pred.add_argument("--channel", choices=["awgn", "rayleigh"], required=True)
    p_pred.add_argument("--equalize", action="store_true")
    p_pred.add_argument("--model", type=Path, default=Path("model.joblib"))

    # Plotting
    p_pber = sub.add_parser("plot-ber", help="Plot BER curves from sweep JSON files")
    p_pber.add_argument("files", nargs="+", type=str, help="Paths to sweep JSON files")
    p_pber.add_argument("--out", type=Path)

    p_pconst = sub.add_parser("plot-const", help="Plot constellation snapshot")
    p_pconst.add_argument("--scheme", choices=["BPSK", "QPSK", "16QAM"], required=True)
    p_pconst.add_argument("--channel", choices=["awgn", "rayleigh"], required=True)
    p_pconst.add_argument("--snr_db", type=float, required=True)
    p_pconst.add_argument("--num_symbols", type=int, default=2000)
    p_pconst.add_argument("--equalize", action="store_true")
    p_pconst.add_argument("--out", type=Path)

    p_peye = sub.add_parser("plot-eye", help="Plot eye diagram slices")
    p_peye.add_argument("--scheme", choices=["BPSK", "QPSK", "16QAM"], required=True)
    p_peye.add_argument("--channel", choices=["awgn", "rayleigh"], required=True)
    p_peye.add_argument("--snr_db", type=float, required=True)
    p_peye.add_argument("--sps", type=int, default=8)
    p_peye.add_argument("--num_symbols", type=int, default=500)
    p_peye.add_argument("--equalize", action="store_true")
    p_peye.add_argument("--out", type=Path)

    p_pimp = sub.add_parser("plot-importances", help="Plot feature importances from trained model")
    p_pimp.add_argument("--model", type=Path, default=Path("model.joblib"))
    p_pimp.add_argument("--out", type=Path)

    p_all = sub.add_parser("export-all", help="Generate and save all standard figures to a folder")
    p_all.add_argument("--out_dir", type=Path, default=Path("figures"))
    p_all.add_argument("--model", type=Path, default=Path("model.joblib"))
    p_all.add_argument("--sweeps", nargs="*", type=Path, help="Optional sweep JSON files to include in BER plot")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.cmd == "sweep":
        snrs = np.arange(args.snr_start, args.snr_stop + 1e-9, args.snr_step)
        results = run_ber_sweep(
            channel_type=args.channel,
            snr_db_values=snrs,
            num_bits=args.num_bits,
            equalize=args.equalize,
            random_seed=42,
        )
        args.out.write_text(json.dumps(results, indent=2))
        print(f"Saved sweep results to {args.out}")
        return

    if args.cmd == "dataset":
        df = build_dataset(
            num_bits=args.num_bits,
            snr_start=args.snr_start,
            snr_stop=args.snr_stop,
            snr_step=args.snr_step,
            equalize=args.equalize,
            random_seed=123,
        )
        df.to_csv(args.out, index=False)
        print(f"Saved dataset to {args.out}")
        return

    if args.cmd == "train":
        train_and_save_model(dataset_path=args.dataset, model_out_path=args.model_out)
        print(f"Saved model to {args.model_out}")
        return

    if args.cmd == "demo":
        model = load_model(args.model)
        summary = adaptive_demo(
            model=model,
            num_trials=args.num_trials,
            num_bits=args.num_bits,
            equalize=args.equalize,
            random_seed=7,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.cmd == "predict":
        model = load_model(args.model)
        feat = {"snr_db": float(args.snr_db), "channel": args.channel, "equalize": int(args.equalize)}
        X = model.transform_features([feat])
        scheme = model.predict(X)[0]
        print(json.dumps({"input": feat, "predicted_scheme": str(scheme)}))
        return

    # Plotting commands
    if args.cmd == "plot-ber":
        files = [Path(x) for x in args.files]
        plot_ber_curves(files, args.out)
        return

    if args.cmd == "plot-const":
        plot_constellation(args.scheme, args.channel, args.snr_db, args.num_symbols, args.equalize, args.out)
        return

    if args.cmd == "plot-eye":
        plot_eye(args.scheme, args.channel, args.snr_db, args.sps, args.num_symbols, args.equalize, args.out)
        return

    if args.cmd == "plot-importances":
        plot_feature_importances(args.model, args.out)
        return

    if args.cmd == "export-all":
        export_all_figures(args.out_dir, args.sweeps, args.model)
        print(f"Saved figures to {args.out_dir}")
        return


if __name__ == "__main__":
    main()


