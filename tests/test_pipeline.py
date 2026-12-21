"""Smoke tests using generated data; no BEELINE downloads required."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.preprocessing import prepare_dataset
from src.genie3 import infer_genie3
from src.evaluation import align_scores, compute_metrics, save_evaluation


def make_toy_dataset(folder: Path):
    rng = np.random.default_rng(42)
    genes = [f"g{i}" for i in range(6)]
    values = rng.uniform(0.1, 2, size=(40, 6))
    values[:, 1] = 0.7 * values[:, 0] + 0.3 * values[:, 1]
    expression = pd.DataFrame(values, columns=genes)
    expression.index.name = "cell"
    expression.to_csv(folder / "ExpressionData.csv")
    positive = [(genes[i], genes[(i + j) % 6]) for i in range(6) for j in (1, 2)]
    pd.DataFrame(positive, columns=["from", "to"]).to_csv(folder / "GroundTruth.csv", index=False)
    return expression


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.raw = make_toy_dataset(self.folder)

    def tearDown(self):
        self.tmp.cleanup()

    def dataset(self):
        return prepare_dataset(self.folder / "ExpressionData.csv", self.folder / "GroundTruth.csv")

    def test_preprocessing(self):
        data = self.dataset()
        self.assertEqual(data.expression.shape, (40, 6))
        self.assertEqual(len(data.candidates), 30)
        self.assertEqual(int(data.candidates.label.sum()), 12)
        self.assertTrue((data.candidates.TF != data.candidates.target).all())

    def test_transposed_input(self):
        self.raw.T.to_csv(self.folder / "ExpressionData.csv")
        self.assertEqual(self.dataset().expression.shape, (40, 6))

    def test_genie3_and_evaluation(self):
        data = self.dataset()
        pred = infer_genie3(data, n_trees=5, n_jobs=1)
        self.assertEqual(len(pred), 30)
        frame = align_scores(data.candidates, pred)
        metrics = compute_metrics(frame, k=10)
        self.assertTrue(0 <= metrics["AUPRC"] <= 1)
        self.assertTrue(0 <= metrics["ROC_AUC"] <= 1)
        save_evaluation(data.candidates, pred, self.folder / "out")
        for filename in ["metrics.csv", "predicted_edges.csv", "pr_curve.png", "roc_curve.png"]:
            self.assertTrue((self.folder / "out" / filename).is_file())

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("torch_geometric"),
        "PyTorch or PyTorch Geometric is not installed",
    )
    def test_genelink_holdout(self):
        from src.genelink import infer_genelink
        data = self.dataset()
        result = infer_genelink(
            data, out_dir=self.folder / "gnn", epochs=3, patience=2,
            device_name="cpu", protocol="holdout", hidden_dim=8, embed_dim=4, heads1=2,
        )
        self.assertEqual(len(result.predictions), len(data.candidates))
        self.assertIsNotNone(result.heldout_candidates)
        self.assertTrue(np.isfinite(result.predictions.importance).all())
        splits = result.edge_splits
        train = set(map(tuple, splits.loc[splits.split == "train_negative_pool", ["TF", "target"]].values))
        test = set(map(tuple, splits.loc[splits.split == "test_negative", ["TF", "target"]].values))
        val = set(map(tuple, splits.loc[splits.split == "validation_negative", ["TF", "target"]].values))
        self.assertFalse(train & test or train & val or val & test)


if __name__ == "__main__":
    unittest.main()
