"""Reproduce the local audit and classical-router experiments without API calls."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path
from zipfile import ZipFile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
SEED = 42


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def scores(y: pd.Series, pred: np.ndarray, labels: list[str]) -> dict[str, float]:
    accuracy = float(accuracy_score(y, pred))
    return {"accuracy": accuracy,
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "misroutes_per_1000": (1 - accuracy) * 1000}


def model(config: dict) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, config["max_ngram"]),
                                  min_df=2, max_features=60000, sublinear_tf=True)),
        ("classifier", LogisticRegression(C=config["C"], class_weight=config["class_weight"],
                                          solver="lbfgs", max_iter=500, random_state=SEED)),
    ])


def fit_logged(name: str, config: dict, train: pd.DataFrame, test: pd.DataFrame,
               labels: list[str], output: Path, split: str) -> tuple[Pipeline, dict]:
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    pipe = model(config)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({**config, "seed": SEED, "split": split,
                           "input": "narrative only", "train_rows": len(train),
                           "evaluation_rows": len(test), "max_features": 60000, "min_df": 2,
                           "sublinear_tf": True, "solver": "lbfgs", "max_iter": 500})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            pipe.fit(train["narrative"], train["desk"])
        convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        pred = pipe.predict(test["narrative"])
        metrics = scores(test["desk"], pred, labels)
        mlflow.log_metrics(metrics)
        save_json(directory / "metrics.json", {**metrics, "run_id": run.info.run_id,
                                               "convergence_warnings": convergence})
        save_json(directory / "classification_report.json", classification_report(
            test["desk"], pred, labels=labels, output_dict=True, zero_division=0))
        matrix = confusion_matrix(test["desk"], pred, labels=labels)
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(directory / "confusion_matrix.csv")
        fig, ax = plt.subplots(figsize=(10, 8))
        image = ax.imshow(matrix, cmap="Blues")
        ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
               xticklabels=labels, yticklabels=labels, xlabel="Predicted desk", ylabel="Actual desk",
               title=name)
        plt.setp(ax.get_xticklabels(), rotation=50, ha="right")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black", fontsize=8)
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(directory / "confusion_matrix.png", dpi=140)
        plt.close(fig)
        evidence = test[["complaint_id", "desk", "narrative"]].copy()
        evidence["prediction"] = pred
        evidence.to_csv(directory / "predictions.csv", index=False)
        mlflow.log_artifacts(str(directory), artifact_path="evidence")
        joblib.dump(pipe, ROOT / "models" / f"{name}.joblib")
    print(name, json.dumps(metrics), flush=True)
    return pipe, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true", help="Run tuning, grouped split and drift too")
    args = parser.parse_args()
    data_dir, output = ROOT / "data", ROOT / "results"
    for path in [data_dir, output, ROOT / "models"]:
        path.mkdir(exist_ok=True)
    # Do not open eval_pool.csv: it stays reserved until the learner ID is confirmed.
    with ZipFile(ROOT / "halden_data_pack.zip") as archive:
        for name in ["halden_sample.csv", "drift_window.csv"]:
            (data_dir / name).write_bytes(archive.read(name))
    data = pd.read_csv(data_dir / "halden_sample.csv", dtype={"complaint_id": str})
    assert len(data) == 20000 and data["complaint_id"].is_unique
    assert data[["desk", "narrative"]].notna().all().all()
    labels = sorted(data["desk"].unique().tolist())
    assert len(labels) == 8
    lengths = data["narrative"].str.len()
    prefixes = data["narrative"].str[:60]
    counts = data["desk"].value_counts()
    pd.DataFrame({"count": counts, "share": counts / len(data)}).to_csv(output / "desk_mix.csv")
    audit = {"rows": len(data), "desks": labels,
             "sample_sha256": hashlib.sha256((data_dir / "halden_sample.csv").read_bytes()).hexdigest(),
             "majority_desk": str(counts.index[0]), "majority_baseline_accuracy": float(counts.iloc[0] / len(data)),
             "median_narrative_characters": float(lengths.median()),
             "p99_narrative_characters": float(lengths.quantile(.99)),
             "share_with_XXXX": float(data["narrative"].str.contains("XXXX", regex=False).mean()),
             "rows_in_repeated_prefix_groups": int(prefixes.duplicated(keep=False).sum()),
             "repeated_prefix_excess_rows": int(prefixes.duplicated().sum()),
             "unique_repeated_prefixes": int((prefixes.value_counts() > 1).sum()),
             "prefix_definition": "Exact case-sensitive first 60 characters; no normalisation",
             "python": platform.python_version(), "sklearn": sklearn.__version__, "seed": SEED}
    train, test = train_test_split(data, test_size=.2, stratify=data["desk"], random_state=SEED)
    assert set(train.complaint_id).isdisjoint(test.complaint_id)
    manifest = pd.concat([train[["complaint_id"]].assign(split="train"),
                          test[["complaint_id"]].assign(split="held_out")])
    manifest.to_csv(output / "split_manifest.csv", index=False)
    audit["held_out_rows_with_training_prefix"] = int(test.narrative.str[:60].isin(train.narrative.str[:60]).sum())
    save_json(output / "audit.json", audit)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("Halden-classical-local")
    base = {"max_ngram": 1, "class_weight": None, "C": 1.0}
    fit_logged("baseline", base, train, test, labels, output, "stratified held-out 80/20")
    if args.extended:
        # Choose the variant using an inner validation split; never select on final held-out scores.
        inner_train, validation = train_test_split(train, test_size=.2, stratify=train.desk, random_state=SEED)
        configs = {"control": base,
                   "balanced": {**base, "class_weight": "balanced"},
                   "bigrams": {**base, "max_ngram": 2},
                   "regularisation": {**base, "C": .5}}
        trials = []
        for name, config in configs.items():
            _, metric = fit_logged("validation_" + name, config, inner_train, validation,
                                   labels, output, "inner stratified validation only")
            trials.append({"variant": name, **metric})
        pd.DataFrame(trials).to_csv(output / "validation_comparison.csv", index=False)
        winner = max(trials, key=lambda row: row["macro_f1"])["variant"]
        chosen, metric = fit_logged("selected", configs[winner], train, test, labels, output,
                                    "stratified held-out; selected on inner validation")
        save_json(output / "selection.json", {"winner": winner, "selection_metric": "inner-validation macro_f1",
                                              "held_out": metric, "config": configs[winner]})
        splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
        tr, te = next(splitter.split(data, groups=prefixes))
        assert set(prefixes.iloc[tr]).isdisjoint(prefixes.iloc[te])
        assert set(data.iloc[tr].desk) == set(labels) == set(data.iloc[te].desk)
        grouped, group_metric = fit_logged("grouped_baseline", base, data.iloc[tr], data.iloc[te],
                                           labels, output, "grouped first-60-character prefixes")
        pd.concat([data.iloc[tr][["complaint_id"]].assign(split="train"),
                   data.iloc[te][["complaint_id"]].assign(split="held_out")]).to_csv(output / "grouped_manifest.csv", index=False)
        drift = pd.read_csv(data_dir / "drift_window.csv", dtype={"complaint_id": str})
        assert set(data.complaint_id).isdisjoint(drift.complaint_id)
        drift_pred = chosen.predict(drift.narrative)
        save_json(output / "drift.json", {"training_scope": "selected model trained on 80%; not refit on all sample",
                    "held_out": metric, "later_window": scores(drift.desk, drift_pred, labels),
                    "held_out_median_length": float(test.narrative.str.len().median()),
                    "drift_median_length": float(drift.narrative.str.len().median()),
                    "held_out_mix": test.desk.value_counts(normalize=True).to_dict(),
                    "drift_mix": drift.desk.value_counts(normalize=True).to_dict()})
        with mlflow.start_run(run_name="selected_drift"):
            mlflow.log_metrics(scores(drift.desk, drift_pred, labels))
            mlflow.log_artifact(str(output / "drift.json"))
    previous_status = json.loads((output / "status.json").read_text()) if (output / "status.json").exists() else {}
    save_json(output / "status.json", {**previous_status, "local_classical_complete": True,
              "extended_runs_complete": args.extended or previous_status.get("extended_runs_complete", False),
              "personal_eval40_generated": previous_status.get("personal_eval40_generated", False),
              "LLM_calls_made": previous_status.get("LLM_calls_made", 0), "submission_ready": False,
              "remaining": previous_status.get("remaining", ["Confirm learner ID and tier", "Configure two providers and quotas",
                            "Run personal eval40 and LLM router", "Complete LLM critique gate",
                            "Write own error analysis and final memo", "Security experiments if aiming for A",
                            "GitHub and LMS submission"])})


if __name__ == "__main__":
    main()
