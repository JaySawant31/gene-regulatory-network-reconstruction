"""Shared ranking metrics and non-interactive plots for both models."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve


def align_scores(candidates: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Join every candidate with exactly one score; fail if any score is missing."""
    frame = candidates.merge(
        predictions[["TF", "target", "importance"]],
        on=["TF", "target"], how="left", validate="one_to_one",
    )
    if frame.importance.isna().any() or not np.isfinite(frame.importance).all():
        raise ValueError("Incomplete or non-finite prediction scores.")
    return frame


def topk_metrics(frame: pd.DataFrame, k: int) -> tuple[float, float, float]:
    """Deterministic tie-breaking in candidate order; k is clipped to available edges."""
    k = min(k, len(frame))
    if k <= 0:
        return float("nan"), float("nan"), float("nan")
    top = frame.sort_values("importance", ascending=False, kind="stable").head(k)
    tp, positives = int(top.label.sum()), int(frame.label.sum())
    precision = tp / k
    recall = tp / positives if positives else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def compute_metrics(frame: pd.DataFrame, k: int = 10) -> dict:
    y = frame.label.to_numpy()
    scores = frame.importance.to_numpy()
    both_classes = len(np.unique(y)) == 2
    metrics = {
        "n_candidate_pairs": len(frame),
        "n_true_edges": int(y.sum()),
        "n_nonzero_predicted_edges": int((scores > 0).sum()),
        # The report calls average precision AUPRC, consistent with the notebook.
        "AUPRC": float(average_precision_score(y, scores)) if both_classes else float("nan"),
        "ROC_AUC": float(roc_auc_score(y, scores)) if both_classes else float("nan"),
    }
    for size, suffix in [(k, str(k)), (int(y.sum()), "E")]:
        precision, recall, f1 = topk_metrics(frame, size)
        metrics.update({f"Precision@{suffix}": precision, f"Recall@{suffix}": recall, f"F1@{suffix}": f1})
    return metrics


def save_curves(frame: pd.DataFrame, metrics: dict, out_dir: Path) -> None:
    y, scores = frame.label.to_numpy(), frame.importance.to_numpy()
    if len(np.unique(y)) != 2:
        return
    precision, recall, _ = precision_recall_curve(y, scores)
    fpr, tpr, _ = roc_curve(y, scores)
    for x, z, title, xlabel, ylabel, filename in [
        (recall, precision, f"Precision-recall (AP = {metrics['AUPRC']:.4f})",
         "Recall", "Precision", "pr_curve.png"),
        (fpr, tpr, f"ROC (AUC = {metrics['ROC_AUC']:.4f})",
         "False positive rate", "True positive rate", "roc_curve.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(x, z, linewidth=2)
        if filename == "roc_curve.png":
            ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title, xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=200)
        plt.close(fig)


def save_evaluation(
    candidates: pd.DataFrame, predictions: pd.DataFrame, out_dir: Path, top_k: int = 10
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out_dir / "predicted_edges.csv", index=False)
    predictions.head(20).to_csv(out_dir / "top20_predicted_edges.csv", index=False)
    frame = align_scores(candidates, predictions)
    frame.to_csv(out_dir / "evaluation_pairs.csv", index=False)
    metrics = compute_metrics(frame, top_k)
    pd.DataFrame([metrics]).to_csv(out_dir / "metrics.csv", index=False)
    save_curves(frame, metrics, out_dir)
    return metrics
