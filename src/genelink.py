"""GeneLink-inspired supervised GAT link prediction (PyTorch Geometric)."""
import copy
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from sklearn.metrics import average_precision_score

from .preprocessing import Dataset


@dataclass
class GeneLinkResult:
    predictions: pd.DataFrame
    history: pd.DataFrame
    best_val_auprc: float
    edge_splits: pd.DataFrame
    heldout_candidates: pd.DataFrame | None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_node_features(expression: pd.DataFrame) -> np.ndarray:
    """Transpose cells x genes and z-normalize each gene's expression profile."""
    x = expression.T.to_numpy(dtype=np.float32)
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)


class GeneLinkLike(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, embed_dim: int = 32,
                 heads1: int = 4, dropout: float = 0.2, score_mode: str = "mlp"):
        super().__init__()
        self.dropout = dropout
        self.score_mode = score_mode
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads1, concat=True,
                            dropout=dropout, add_self_loops=True)
        self.gat2 = GATConv(hidden_dim * heads1, embed_dim, heads=1, concat=False,
                            dropout=dropout, add_self_loops=True)
        self.src_mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.dst_mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        if score_mode == "mlp":
            self.edge_mlp = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(embed_dim, 1),
            )

    def encode(self, x, edge_index):
        hidden = F.elu(self.gat1(x, edge_index))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return F.elu(self.gat2(hidden, edge_index))

    def score_pairs(self, z, src_idx, dst_idx):
        src_z, dst_z = self.src_mlp(z[src_idx]), self.dst_mlp(z[dst_idx])
        if self.score_mode == "dot":
            return (src_z * dst_z).sum(dim=-1)
        return self.edge_mlp(torch.cat([src_z, dst_z], dim=-1)).squeeze(-1)


def split_positive_edges(positives: pd.DataFrame, seed: int):
    """Original project split: approximately 80/10/10, at least one in each split."""
    shuffled = positives.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    if n < 3:
        raise ValueError("GeneLink needs at least three positive candidate edges.")
    n_val = max(1, round(n * 0.1))
    n_test = max(1, round(n * 0.1))
    n_train = n - n_val - n_test
    return (
        shuffled.iloc[:n_train].reset_index(drop=True),
        shuffled.iloc[n_train:n_train + n_val].reset_index(drop=True),
        shuffled.iloc[n_train + n_val:].reset_index(drop=True),
    )


def sample_edges(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return pool.sample(n=min(n, len(pool)), random_state=seed).reset_index(drop=True)


def _pair_indices(frame, gene_to_idx, device):
    src = torch.tensor(frame.TF.map(gene_to_idx).to_numpy(), dtype=torch.long, device=device)
    dst = torch.tensor(frame.target.map(gene_to_idx).to_numpy(), dtype=torch.long, device=device)
    return src, dst


def _labeled(positives: pd.DataFrame, negatives: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([positives.assign(label=1), negatives.assign(label=0)], ignore_index=True)


def infer_genelink(
    dataset: Dataset, *, out_dir: Path, seed: int = 42, epochs: int = 200,
    patience: int = 50, lr: float = 1e-3, weight_decay: float = 1e-4,
    hidden_dim: int = 64, embed_dim: int = 32, heads1: int = 4,
    dropout: float = 0.2, score_mode: str = "mlp", protocol: str = "report",
    device_name: str = "auto", batch_size: int = 65536,
) -> GeneLinkResult:
    """Train from observed regulatory edges, then rank the entire candidate graph.

    report: reproduce the notebook's positive split and negative sampling pool.
    holdout: reserve disjoint validation/test negatives and score a separate test split.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else torch.device(device_name)
    # Tiny curated graphs benefit from one CPU thread (less overhead).
    if device.type == "cpu" and dataset.expression.shape[1] < 100:
        torch.set_num_threads(1)
    gene_to_idx = {g: i for i, g in enumerate(dataset.expression.columns)}
    features = torch.tensor(build_node_features(dataset.expression), dtype=torch.float32, device=device)
    train_pos, val_pos, test_pos = split_positive_edges(dataset.positive_edges, seed)
    negative_pool = dataset.candidates.loc[dataset.candidates.label == 0, ["TF", "target"]].reset_index(drop=True)
    if negative_pool.empty:
        raise ValueError("No negative candidate edges.")
    val_neg = sample_edges(negative_pool, len(val_pos), seed + 100)
    test_candidates = None
    if protocol == "holdout":
        # Reserve all evaluation negatives before training; none may be resampled.
        shuffled = negative_pool.sample(frac=1.0, random_state=seed + 100).reset_index(drop=True)
        n_val = len(val_pos)
        n_test = len(test_pos)
        if len(shuffled) < n_val + n_test + 1:
            raise ValueError("Too few negative edges for a disjoint holdout split.")
        val_neg = shuffled.iloc[:n_val]
        test_neg = shuffled.iloc[n_val:n_val + n_test]
        train_pool = shuffled.iloc[n_val + n_test:]
        test_candidates = _labeled(test_pos, test_neg)
    else:
        # Historical protocol can reuse validation negatives during training.
        # Its full-network scores must not be described as held-out performance.
        train_pool = negative_pool

    idx_src, idx_dst = _pair_indices(train_pos, gene_to_idx, device)
    train_graph = torch.stack([idx_src, idx_dst])
    model = GeneLinkLike(features.shape[1], hidden_dim, embed_dim, heads1, dropout, score_mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    val_data = _labeled(val_pos, val_neg)
    val_src, val_dst = _pair_indices(val_data, gene_to_idx, device)
    best_state, best_score, stale = None, -np.inf, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_neg = sample_edges(train_pool, len(train_pos), seed + epoch)
        batch = _labeled(train_pos, train_neg).sample(frac=1, random_state=seed + epoch)
        src, dst = _pair_indices(batch, gene_to_idx, device)
        labels = torch.tensor(batch.label.to_numpy(), dtype=torch.float32, device=device)
        optimizer.zero_grad()
        z = model.encode(features, train_graph)
        loss = criterion(model.score_pairs(z, src, dst), labels)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_prob = torch.sigmoid(model.score_pairs(model.encode(features, train_graph), val_src, val_dst)).cpu().numpy()
            val_ap = float(average_precision_score(val_data.label.to_numpy(), val_prob))
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "val_auprc": val_ap})
        if val_ap > best_score:
            best_score = val_ap
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | loss {loss.item():.4f} | validation AP {val_ap:.4f}")
        if stale >= patience:
            print(f"Early stopping: epoch {epoch}")
            break
    model.load_state_dict(best_state)
    model.eval()
    scored = dataset.candidates[["TF", "target"]].copy()
    scores = []
    with torch.no_grad():
        embeddings = model.encode(features, train_graph)
        for start in range(0, len(scored), batch_size):
            src, dst = _pair_indices(scored.iloc[start:start + batch_size], gene_to_idx, device)
            scores.extend(torch.sigmoid(model.score_pairs(embeddings, src, dst)).cpu().tolist())
    scored["importance"] = scores
    scored = scored.sort_values("importance", ascending=False, kind="stable").reset_index(drop=True)

    splits = [
        train_pos.assign(split="train_positive", label=1),
        val_pos.assign(split="validation_positive", label=1),
        test_pos.assign(split="test_positive", label=1),
        val_neg.assign(split="validation_negative", label=0),
    ]
    if protocol == "holdout":
        splits.append(test_neg.assign(split="test_negative", label=0))
        splits.append(train_pool.assign(split="train_negative_pool", label=0))
    else:
        splits.append(negative_pool.assign(split="shared_negative_pool", label=0))
    out_dir.mkdir(parents=True, exist_ok=True)
    return GeneLinkResult(scored, pd.DataFrame(history), float(best_score),
                          pd.concat(splits, ignore_index=True), test_candidates)
