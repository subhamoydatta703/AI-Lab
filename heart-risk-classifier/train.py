"""Fit final demonstration models using the frozen inner selection procedure."""

import argparse
import pickle
from datetime import datetime, timezone

import pandas as pd

from common import (
    ROOT,
    SCHEMA_VERSION,
    code_hashes,
    environment,
    load_config,
    read_json,
    run_paths,
    sha256,
    write_json,
)
from data_prep import development_data, verify_snapshot
from modeling import make_estimator
from schema import MODES
from selection import select_model


def fit_final(config, run_id):
    report_dir, artifact_dir = run_paths(run_id)
    frozen = read_json(report_dir / "protocol.json")
    if frozen["config"] != config:
        raise ValueError("Config differs from evaluated protocol")
    if frozen["data_hashes"] != verify_snapshot()["sha256"]:
        raise ValueError("Dataset differs from evaluated protocol")
    for module in ("modeling.py", "features.py", "schema.py", "selection.py", "splitting.py"):
        if frozen["code_hashes"][module] != code_hashes()[module]:
            raise ValueError(f"Training implementation changed ({module}); use a new run ID")
    if not (report_dir / "internal_metrics.json").exists():
        raise ValueError("Finish nested evaluation before fitting final models")
    candidates = read_json(report_dir / "candidate_configurations.json")
    _, X, y = development_data()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for mode, columns in MODES.items():
        path = artifact_dir / f"{mode}_model.pkl"
        if path.exists():
            print(f"Preserving existing final {mode} model; use a new run ID to retrain.", flush=True)
            summaries[mode] = read_json(artifact_dir / f"{mode}_metadata.json")
            continue
        print(f"Final training-only selection: {mode}", flush=True)
        winner, rows, tables = select_model(X[columns], y, mode, config, candidates, config["seeds"][0])
        model = make_estimator(winner, mode, config).fit(X[columns], y)
        background = X[columns].sample(min(40, len(X)), random_state=config["candidate_seed"]).copy()
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "run_id": run_id,
            "columns": columns,
            "positive_class": 1,
            "candidate": winner,
            "threshold": winner["threshold"],
            "selection_status": winner["status"],
            "score_bands": config["score_bands"],
            "show_score_bands": config["show_score_bands"],
            "training_rows": len(X),
            "training_cohort": "cleveland",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "environment": environment(),
            "code_hashes": code_hashes(),
            "data_hashes": verify_snapshot()["sha256"],
            "config_sha256": sha256(report_dir / "protocol.json"),
            "numeric_support": {
                c: [float(X[c].min()), float(X[c].max())]
                for c in columns
                if c in ("age", "trestbps", "chol", "thalach", "oldpeak")
            },
            "evaluation_reference": str((report_dir / "internal_metrics.json").relative_to(ROOT)),
            "scope": "Educational recorded disease-presence classifier, not future-event risk",
        }
        artifact = {"model": model, "background": background, "metadata": metadata}
        with path.open("wb") as f:
            pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)
        metadata["artifact_sha256"] = sha256(path)
        write_json(artifact_dir / f"{mode}_metadata.json", metadata)
        pd.DataFrame(rows).to_csv(report_dir / f"{mode}_final_selection.csv", index=False)
        pd.concat(tables).to_csv(
            report_dir / f"{mode}_final_thresholds.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        summaries[mode] = metadata
        print(
            f"Saved {mode}: {winner['id']}, threshold={winner['threshold']:.4f}, {winner['status']}",
            flush=True,
        )
    write_json(artifact_dir / "model_metadata.json", summaries)
    write_json(artifact_dir / "model_metrics.json", read_json(report_dir / "internal_metrics.json"))
    write_json(ROOT / "artifacts" / "current.json", {"run_id": run_id})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str)
    p.add_argument("--run-id")
    p.add_argument("--fit-final", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    fit_final(cfg, args.run_id or cfg["run_id"])
