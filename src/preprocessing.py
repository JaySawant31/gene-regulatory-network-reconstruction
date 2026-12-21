"""Read expression and reference-network CSV files and build candidate edges."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    expression: pd.DataFrame
    tfs: list[str]
    candidates: pd.DataFrame  # TF, target, label
    positive_edges: pd.DataFrame  # reference file order (used for the seeded split)


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=None, engine="python")


def load_ground_truth(path: Path) -> pd.DataFrame:
    """Accept the notebook's from/to columns; ignore optional edge weights."""
    gt = _read_table(path)
    gt.columns = gt.columns.astype(str).str.strip()
    if {"from", "to"}.issubset(gt.columns):
        gt = gt.rename(columns={"from": "TF", "to": "target"})
    elif {"source", "target"}.issubset(gt.columns):
        gt = gt.rename(columns={"source": "TF"})
    elif not {"TF", "target"}.issubset(gt.columns):
        raise ValueError(f"{path}: expected from/to, source/target, or TF/target columns.")
    gt = gt[["TF", "target"]].dropna().astype(str)
    for col in ("TF", "target"):
        gt[col] = gt[col].str.strip()
    return gt[(gt.TF != "") & (gt.target != "")].drop_duplicates().reset_index(drop=True)


def load_expression(path: Path, gt: pd.DataFrame, orientation: str = "auto") -> pd.DataFrame:
    """Return cells x genes. Auto-detect using overlap with reference gene names."""
    raw = _read_table(path)
    if raw.shape[1] < 2:
        raise ValueError(f"{path}: must contain an ID column and expression values.")
    raw = raw.set_index(raw.columns[0])
    raw.index = raw.index.astype(str).str.strip()
    raw.columns = raw.columns.astype(str).str.strip()
    genes = set(gt.TF) | set(gt.target)
    if orientation == "auto":
        col_overlap = len(genes.intersection(raw.columns))
        row_overlap = len(genes.intersection(raw.index))
        if col_overlap == row_overlap:
            raise ValueError("Cannot infer expression orientation. Specify --orientation cells-by-genes or genes-by-cells.")
        orientation = "cells-by-genes" if col_overlap > row_overlap else "genes-by-cells"
    if orientation == "genes-by-cells":
        raw = raw.T
    if raw.columns.duplicated().any():
        raise ValueError("Duplicate gene names in expression matrix.")
    # Preserve the notebook's numeric conversion and zero-fill behavior.
    expr = raw.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if not np.isfinite(expr.to_numpy()).all():
        raise ValueError("Expression contains infinite values.")
    return expr


def filter_genes(
    expr: pd.DataFrame,
    tf_names: list[str],
    enabled: bool = True,
    min_cells_frac: float = 0.05,
    min_cells_abs: int = 3,
    top_var_genes: int = 2000,
    log1p: bool = False,
) -> pd.DataFrame:
    """Prevalence filter, variance cap and TF retention (not a fixed 2,000-gene count)."""
    filtered = expr.copy()
    if enabled:
        min_cells = max(min_cells_abs, int(np.ceil(min_cells_frac * len(expr))))
        filtered = filtered.loc[:, (filtered > 0).sum(axis=0) >= min_cells].copy()
    if log1p:
        if (filtered < 0).any().any():
            raise ValueError("--log1p is intended for nonnegative expression.")
        filtered = np.log1p(filtered)
    if enabled and filtered.shape[1] > top_var_genes:
        keep = set(filtered.var(axis=0).nlargest(top_var_genes).index)
        keep.update(set(tf_names).intersection(filtered.columns))
        filtered = filtered.loc[:, [gene for gene in filtered.columns if gene in keep]]
    if filtered.shape[1] < 2:
        raise ValueError("Fewer than two genes remain; relax filtering or check orientation.")
    return filtered


def build_candidate_pairs(tfs: list[str], genes: list[str], gt: pd.DataFrame) -> pd.DataFrame:
    """All directed TF-target pairs excluding self-loops, with binary reference labels."""
    pairs = pd.MultiIndex.from_product(
        [sorted(tfs), sorted(genes)], names=["TF", "target"]
    ).to_frame(index=False)
    pairs = pairs[pairs.TF != pairs.target].reset_index(drop=True)
    labeled = pairs.merge(
        gt.assign(label=1), on=["TF", "target"], how="left", validate="one_to_one"
    )
    labeled["label"] = labeled.label.fillna(0).astype(int)
    return labeled


def prepare_dataset(
    expression_path: Path,
    ground_truth_path: Path,
    *,
    orientation: str = "auto",
    filtering: bool = True,
    min_cells_frac: float = 0.05,
    min_cells_abs: int = 3,
    top_var_genes: int = 2000,
    log1p: bool = False,
    tf_list: Path | None = None,
) -> Dataset:
    gt = load_ground_truth(ground_truth_path)
    expr = load_expression(expression_path, gt, orientation)
    # The original project uses reference source genes as the regulator list.
    # Supply an independent TF list (one gene per line) to avoid that assumption.
    regulators = set(gt.TF)
    if tf_list is not None:
        regulators = {line.strip() for line in tf_list.read_text().splitlines() if line.strip()}
    tfs = sorted(regulators.intersection(expr.columns))
    if not tfs:
        raise ValueError("No regulators match expression gene names.")
    expr = filter_genes(expr, tfs, filtering, min_cells_frac, min_cells_abs, top_var_genes, log1p)
    tfs = sorted(set(tfs).intersection(expr.columns))
    if not tfs:
        raise ValueError("No regulator genes remain after filtering.")
    candidates = build_candidate_pairs(tfs, expr.columns.tolist(), gt)
    if candidates.label.nunique() != 2:
        raise ValueError("Benchmark needs both known positives and candidate non-edges.")
    positive_edges = gt.loc[
        gt.TF.isin(tfs) & gt.target.isin(expr.columns) & (gt.TF != gt.target)
    ].reset_index(drop=True)
    return Dataset(expression=expr, tfs=tfs, candidates=candidates, positive_edges=positive_edges)
