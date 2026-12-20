"""Run the three HSC variants described in the CSE 7850 project report."""
import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_experiment import parser as experiment_parser, run

VARIANTS = ("HSC-2000-1", "HSC-2000-1-50", "HSC-2000-1-70")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("results/runs"))
    # Remaining arguments are forwarded to run_experiment.py.
    args, extra = p.parse_known_args()
    frames = []
    for name in VARIANTS:
        print(f"\n========== {name} ==========")
        config = experiment_parser().parse_args([
            "--data-dir", str(args.data_root / name),
            "--out-dir", str(args.out_dir / name), *extra
        ])
        frames.append(run(config))
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(args.out_dir / "benchmark_comparison.csv", index=False)
    full = combined.loc[combined.evaluation == "full_candidate"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["AUPRC", "ROC_AUC"]):
        for model_name, group in full.groupby("model"):
            ordered = group.set_index("dataset").reindex(VARIANTS)
            ax.plot([0, 50, 70], ordered[metric], "o-", label=model_name)
        ax.set(xlabel="Simulated dropout (%)", ylabel=metric, ylim=(0, 1), xticks=[0, 50, 70])
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "benchmark_comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
