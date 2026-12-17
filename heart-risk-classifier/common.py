"""Shared paths, strict JSON, environment and provenance helpers."""

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = 1


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    return {
        "python": platform.python_version(),
        **{
            n: importlib.metadata.version(n)
            for n in ("numpy", "pandas", "scikit-learn", "shap", "streamlit", "matplotlib")
        },
    }


def code_hashes():
    return {p.name: sha256(p) for p in sorted(ROOT.glob("*.py"))}


def load_config(path=None):
    return read_json(path or ROOT / "config.json")


def run_paths(run_id):
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Run ID must be a single directory name")
    report_dir = ROOT / "reports" / run_id
    # Accept an existing run relocated alongside test fixtures without moving or
    # overwriting the user's files. New runs still use the canonical reports folder.
    relocated = ROOT / "tests" / run_id
    if not report_dir.exists() and (relocated / "internal_metrics.json").is_file():
        report_dir = relocated
    return report_dir, ROOT / "artifacts" / run_id
