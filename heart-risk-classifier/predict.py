"""Single validated raw-input inference contract for the app, notebook, and tests."""

import pickle

import numpy as np
import pandas as pd

from common import ROOT, SCHEMA_VERSION, environment, read_json, run_paths, sha256
from modeling import positive_scores
from schema import COLUMNS, MODES, validate_features


def current_run_id():
    path = ROOT / "artifacts" / "current.json"
    if not path.exists():
        raise FileNotFoundError("No completed models. Follow the training instructions in README.md")
    return read_json(path)["run_id"]


def load_artifact(mode, run_id=None):
    _, folder = run_paths(run_id or current_run_id())
    path = folder / f"{mode}_model.pkl"
    meta = read_json(folder / f"{mode}_metadata.json")
    if meta["schema_version"] != SCHEMA_VERSION or meta["mode"] != mode:
        raise ValueError("Incompatible artifact schema or input mode")
    if sha256(path) != meta["artifact_sha256"]:
        raise ValueError("Artifact hash mismatch; restore the original trained model")
    versions = environment()
    for package in ("python", "numpy", "pandas", "scikit-learn"):
        expected, actual = meta["environment"][package], versions[package]
        incompatible = (
            expected.split(".")[:2] != actual.split(".")[:2] if package == "python" else expected != actual
        )
        if incompatible:
            raise ValueError(
                f"Incompatible {package}: model used {expected}, current {actual}; use requirements-lock.txt"
            )
    # This application only loads its own locally trained, hash-checked artifacts.
    with path.open("rb") as f:
        artifact = pickle.load(f)
    artifact["metadata"] = meta
    return artifact


def select_mode(raw):
    # Explicit invalid specialized values are errors, not a reason to silently ignore them.
    for c in ("ca", "thal"):
        if c in raw and not pd.isna(raw[c]):
            test = pd.DataFrame([{k: np.nan for k in COLUMNS}])
            test[c] = raw[c]
            validate_features(test)
    return "full" if all(c in raw and not pd.isna(raw[c]) for c in ("ca", "thal")) else "reduced"


def predict_patient(raw, run_id=None, artifact=None):
    unknown = set(raw) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Unknown input fields: {sorted(unknown)}")
    mode = select_mode(raw)
    X = validate_features(pd.DataFrame([raw]), mode, allow_missing=False)
    artifact = artifact or load_artifact(mode, run_id)
    meta = artifact["metadata"]
    if meta["mode"] != mode or meta["columns"] != MODES[mode]:
        raise ValueError("Artifact does not match measurement availability")
    score = float(positive_scores(artifact["model"], X)[0])
    decision = int(score >= meta["threshold"])
    warnings = [
        f"{c} is outside this model's observed training range [{lo:g}, {hi:g}]"
        for c, (lo, hi) in meta["numeric_support"].items()
        if not lo <= float(X[c].iloc[0]) <= hi
    ]
    low, high = meta["score_bands"]
    band = "Low" if score < low else "Medium" if score < high else "High"
    return {
        "mode": mode,
        "score": score,
        "prediction": decision,
        "threshold": meta["threshold"],
        "selection_status": meta["selection_status"],
        "illustrative_band": band
        if meta["show_score_bands"] and meta["selection_status"] != "specificity_floor_not_met"
        else None,
        "warnings": warnings,
        "run_id": meta["run_id"],
        "model_id": meta["candidate"]["id"],
    }
