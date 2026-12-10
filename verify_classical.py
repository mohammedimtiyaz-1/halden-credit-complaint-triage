"""Check real pipeline artifacts for leakage, consistency and tracking completeness."""
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

root = Path(__file__).resolve().parent
results = root / "results"
data = pd.read_csv(root / "data/halden_sample.csv", dtype={"complaint_id": str})
audit = json.loads((results / "audit.json").read_text())
manifest = pd.read_csv(results / "split_manifest.csv", dtype={"complaint_id": str})
assert len(manifest) == 20000 and manifest.complaint_id.is_unique
assert manifest.split.value_counts().to_dict() == {"train": 16000, "held_out": 4000}
assert set(manifest.complaint_id) == set(data.complaint_id)
assert abs(audit["majority_baseline_accuracy"] - data.desk.value_counts(normalize=True).max()) < 1e-12
for directory in sorted(results.iterdir()):
    if not directory.is_dir() or not (directory / "predictions.csv").exists():
        continue
    pred = pd.read_csv(directory / "predictions.csv", dtype={"complaint_id": str})
    metric = json.loads((directory / "metrics.json").read_text())
    assert abs(metric["accuracy"] - accuracy_score(pred.desk, pred.prediction)) < 1e-12
    assert abs(metric["macro_f1"] - f1_score(pred.desk, pred.prediction, average="macro")) < 1e-12
    assert not metric["convergence_warnings"], metric["convergence_warnings"]
    matrix = pd.read_csv(directory / "confusion_matrix.csv", index_col=0)
    assert matrix.to_numpy().sum() == len(pred)
    fitted = joblib.load(root / "models" / (directory.name + ".joblib"))
    np.testing.assert_array_equal(fitted.predict(pred.narrative.iloc[:20]), pred.prediction.iloc[:20])
    if directory.name in ["baseline", "selected"]:
        assert set(pred.complaint_id) == set(manifest.loc[manifest.split == "held_out", "complaint_id"])
    print("Verified", directory.name)
group = pd.read_csv(results / "grouped_manifest.csv", dtype={"complaint_id": str}).merge(data, on="complaint_id")
assert set(group.loc[group.split == "train", "narrative"].str[:60]).isdisjoint(
    group.loc[group.split == "held_out", "narrative"].str[:60])
mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
runs = mlflow.search_runs(experiment_names=["Halden-classical-local"])
assert len(runs) >= 8 and runs.status.eq("FINISHED").all()
print("PASS: metrics independently recomputed, saved models checked, split isolation checked, 8+ MLflow runs verified")
