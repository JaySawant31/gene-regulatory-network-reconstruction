"""Run one BEELINE dataset variant using either or both inference methods."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.preprocessing import prepare_dataset
from src.genie3 import infer_genie3
from src.evaluation import align_scores, compute_metrics, save_evaluation


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def dataset_files(data_dir):
    expression = data_dir / "ExpressionData.csv"
    # Two commonly encountered names in BEELINE data exports.
    reference = next((data_dir / name for name in ("GroundTruth.csv", "GroundTruthNetwork.csv")
                      if (data_dir / name).is_file()), data_dir / "GroundTruth.csv")
    for path in (expression, reference):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See data/README.md.")
    return expression, reference


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True, help="Directory with the two input CSV files")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model", choices=["both", "genie3", "genelink"], default="both")
    p.add_argument("--protocol", choices=["report", "holdout"], default="report")
    p.add_argument("--orientation", choices=["auto", "cells-by-genes", "genes-by-cells"], default="auto")
    p.add_argument("--no-filter", action="store_true")
    p.add_argument("--log1p", action="store_true")
    p.add_argument("--min-cells-frac", type=float, default=0.05)
    p.add_argument("--min-cells-abs", type=nonnegative_int, default=3)
    p.add_argument("--top-var-genes", type=positive_int, default=2000)
    p.add_argument("--tf-list", type=Path, help="Optional text file with one regulator gene per line")
    p.add_argument("--top-k", type=positive_int, default=10)
    p.add_argument("--seed", type=nonnegative_int, default=42)
    p.add_argument("--n-trees", type=positive_int, default=500)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--epochs", type=positive_int, default=200)
    p.add_argument("--patience", type=positive_int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return p


def plot_training_history(history, out_dir):
    for column, title, filename in [
        ("train_loss", "Training loss", "train_loss_curve.png"),
        ("val_auprc", "Validation average precision", "val_auprc_curve.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(history.epoch, history[column])
        ax.set(xlabel="Epoch", ylabel=title, title=title)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=200)
        plt.close(fig)


def run(args):
    expr_path, gt_path = dataset_files(args.data_dir)
    if not 0 <= args.min_cells_frac <= 1:
        raise ValueError("--min-cells-frac must be between 0 and 1")
    if args.n_jobs == 0 or args.lr <= 0:
        raise ValueError("--n-jobs must be nonzero and --lr must be positive")
    if args.protocol == "holdout" and args.model == "genie3":
        raise ValueError("The supervised holdout split requires --model both or --model genelink.")
    dataset = prepare_dataset(
        expr_path, gt_path, orientation=args.orientation, filtering=not args.no_filter,
        min_cells_frac=args.min_cells_frac, min_cells_abs=args.min_cells_abs,
        top_var_genes=args.top_var_genes, log1p=args.log1p, tf_list=args.tf_list,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "n_cells": dataset.expression.shape[0],
        "n_genes_after_filtering": dataset.expression.shape[1],
        "n_candidate_tfs": len(dataset.tfs),
        "n_candidate_pairs": len(dataset.candidates),
        "n_true_edges": int(dataset.candidates.label.sum()),
    }
    print("Dataset:", metadata)
    (args.out_dir / "run_config.json").write_text(json.dumps(
        {"arguments": vars(args), "dataset": metadata}, default=str, indent=2
    ) + "\n")
    (args.out_dir / "filtered_genes.txt").write_text("\n".join(dataset.expression.columns) + "\n")
    dataset.candidates.to_csv(args.out_dir / "candidate_edges.csv", index=False)

    predictions = {}
    result = None
    if args.model in ("both", "genie3"):
        print("\nGENIE3-style ExtraTrees")
        predictions["genie3"] = infer_genie3(dataset, args.n_trees, args.seed, args.n_jobs)
    if args.model in ("both", "genelink"):
        try:
            from src.genelink import infer_genelink
        except ImportError as exc:
            raise RuntimeError("Install PyTorch and PyTorch Geometric; see README.md.") from exc
        print("\nGeneLink-inspired GAT")
        gnn_dir = args.out_dir / "genelink"
        result = infer_genelink(dataset, out_dir=gnn_dir, seed=args.seed, epochs=args.epochs,
                                patience=args.patience, lr=args.lr, protocol=args.protocol,
                                device_name=args.device)
        predictions["genelink"] = result.predictions
        result.history.to_csv(gnn_dir / "training_history.csv", index=False)
        result.edge_splits.to_csv(gnn_dir / "edge_splits.csv", index=False)
        plot_training_history(result.history, gnn_dir)

    rows = []
    for name, prediction in predictions.items():
        model_dir = args.out_dir / name
        metrics = save_evaluation(dataset.candidates, prediction, model_dir, args.top_k)
        row = {"dataset": args.data_dir.name, "model": name, "protocol": args.protocol,
               "evaluation": "full_candidate", **metadata, **metrics}
        if name == "genelink" and result is not None:
            row["best_val_auprc"] = result.best_val_auprc
        rows.append(row)
        if result is not None and result.heldout_candidates is not None:
            frame = align_scores(result.heldout_candidates, prediction)
            frame.to_csv(model_dir / "heldout_evaluation_pairs.csv", index=False)
            test_metrics = compute_metrics(frame, args.top_k)
            pd.DataFrame([test_metrics]).to_csv(model_dir / "heldout_metrics.csv", index=False)
            rows.append({"dataset": args.data_dir.name, "model": name, "protocol": args.protocol,
                         "evaluation": "heldout_edges", "n_cells": metadata["n_cells"],
                         "n_genes_after_filtering": metadata["n_genes_after_filtering"], **test_metrics})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(args.out_dir / "comparison.csv", index=False)
    print("\nResults:\n", comparison[["model", "evaluation", "AUPRC", "ROC_AUC"]].to_string(index=False))
    print("Saved outputs:", args.out_dir)
    return comparison


if __name__ == "__main__":
    run(parser().parse_args())
