"""GENIE3-inspired GRN inference with one ExtraTrees model per target."""
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from .preprocessing import Dataset


def infer_genie3(
    dataset: Dataset, n_trees: int = 500, seed: int = 42, n_jobs: int = -1
) -> pd.DataFrame:
    """Rank directed interactions using target-specific feature importances."""
    expr = dataset.expression
    rows = []
    for target in expr.columns:
        predictors = [tf for tf in dataset.tfs if tf != target]
        if not predictors:
            continue
        model = ExtraTreesRegressor(
            n_estimators=n_trees,
            max_features="sqrt",
            random_state=seed,
            n_jobs=n_jobs,
        )
        model.fit(expr[predictors].to_numpy(), expr[target].to_numpy())
        rows.extend(
            (tf, target, float(score))
            for tf, score in zip(predictors, model.feature_importances_)
        )
    if not rows:
        raise ValueError("No edges could be inferred.")
    return pd.DataFrame(rows, columns=["TF", "target", "importance"]).sort_values(
        "importance", ascending=False, kind="stable"
    ).reset_index(drop=True)
