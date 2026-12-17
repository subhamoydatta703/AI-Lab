"""Explicit official-data acquisition, audit, and hash-verified offline loading."""

import argparse
import urllib.request
import zipfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd

from common import ROOT, read_json, sha256, write_json
from schema import CATEGORIES, COLUMNS, MODES, binary_target, validate_features

DATA = ROOT / "data"
URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}


def download():
    if (DATA / "manifest.json").exists():
        verify_snapshot()
        print("Verified existing snapshot; no download needed.")
        return
    request = urllib.request.Request(URL, headers={"User-Agent": "HeartRiskCollegeProject/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        content = response.read()
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "heart-disease.zip").write_bytes(content)
    with zipfile.ZipFile(BytesIO(content)) as z:
        for name in [*FILES.values(), "heart-disease.names"]:
            matches = [n for n in z.namelist() if Path(n).name == name]
            if len(matches) != 1:
                raise ValueError(f"Archive missing/ambiguous file {name}")
            (raw / name).write_bytes(z.read(matches[0]))
    write_json(
        DATA / "manifest.json",
        {
            "url": URL,
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "license": "CC BY 4.0 per UCI dataset page; attribution in data/README.md",
            "target_mapping": "0 -> 0; original 1,2,3,4 -> 1",
            "parsing": "headerless CSV; 13 original features then num; ? is missing",
            "sha256": {p.name: sha256(p) for p in sorted(raw.iterdir()) if p.is_file()},
        },
    )
    print(f"Cached official archive and four cohorts in {raw}")


def verify_snapshot():
    path = DATA / "manifest.json"
    if not path.exists():
        raise FileNotFoundError("Dataset not cached. Run python data_prep.py --download")
    manifest = read_json(path)
    for name, expected in manifest["sha256"].items():
        if sha256(DATA / "raw" / name) != expected:
            raise ValueError(f"Dataset hash mismatch: {name}")
    return manifest


def load_cohort(cohort="cleveland"):
    verify_snapshot()
    frame = pd.read_csv(DATA / "raw" / FILES[cohort], header=None, names=COLUMNS + ["num"], na_values="?")
    for c in frame:
        frame[c] = pd.to_numeric(frame[c], errors="raise")
    frame.insert(0, "row_id", [f"{cohort}:{i:04d}" for i in range(len(frame))])
    frame.insert(1, "cohort", cohort)
    return frame


def feature_groups(frame, mode="full"):
    return pd.util.hash_pandas_object(frame[MODES[mode]].fillna(-99999).astype(float), index=False).astype(
        str
    )


def audit():
    result = {"source": verify_snapshot(), "cohorts": {}}
    for cohort in FILES:
        df = load_cohort(cohort)
        bad = {
            c: sorted(df.loc[df[c].notna() & ~df[c].isin(v), c].unique().tolist())
            for c, v in CATEGORIES.items()
        }
        result["cohorts"][cohort] = {
            "rows": len(df),
            "raw_target_counts": {str(k): int(v) for k, v in df.num.value_counts().sort_index().items()},
            "missing": {c: int(df[c].isna().sum()) for c in COLUMNS},
            "invalid_categories": {c: v for c, v in bad.items() if v},
            "nonpositive_measurements": {
                c: int((df[c] <= 0).sum()) for c in ("age", "trestbps", "chol", "thalach")
            },
            "negative_oldpeak": int((df.oldpeak < 0).sum()),
            "exact_feature_duplicate_rows": int(feature_groups(df).duplicated().sum()),
        }
    DATA.joinpath("processed").mkdir(parents=True, exist_ok=True)
    write_json(DATA / "data_audit.json", result)
    print(
        pd.DataFrame(
            {
                c: {"rows": a["rows"], "missing_cells": sum(a["missing"].values())}
                for c, a in result["cohorts"].items()
            }
        ).T.to_string()
    )
    return result


def development_data():
    df = load_cohort()
    return df, validate_features(df[COLUMNS]), binary_target(df.num)


def external_data(cohort, mode, development):
    """Complete supported inputs only; missing/invalids and development overlaps are excluded.

    Zero pressure/cholesterol/heart rate is unavailable, never a measured zero.
    Exclusion reasons are counted independently and can overlap. No fitted
    transformation or threshold is learned from these cohorts.
    """
    df = load_cohort(cohort)
    columns = MODES[mode]
    valid = pd.Series(True, index=df.index)
    checks = {
        "missing_required_measurement": df[columns].isna().any(axis=1),
        "invalid_target": ~df.num.isin([0, 1, 2, 3, 4]),
    }
    checks["invalid_category"] = pd.concat(
        [df[c].notna() & ~df[c].isin(CATEGORIES[c]) for c in columns if c in CATEGORIES], axis=1
    ).any(axis=1)
    checks["invalid_numeric"] = pd.concat(
        [
            (df[c] <= 0) if c in ("age", "trestbps", "chol", "thalach") else (df[c] < 0)
            for c in columns
            if c not in CATEGORIES
        ],
        axis=1,
    ).any(axis=1)
    checks["overlap_with_development_features"] = feature_groups(df, mode).isin(
        set(feature_groups(development, mode))
    )
    reasons = {}
    for reason, mask in checks.items():
        reasons[reason] = int(mask.sum())
        valid &= ~mask
    subset = df.loc[valid].copy()
    duplicates = feature_groups(subset, mode).duplicated()
    reasons["within_cohort_duplicate_rows"] = int(duplicates.sum())
    subset = subset.loc[~duplicates]
    eligibility = {
        "cohort": cohort,
        "mode": mode,
        "source_rows": len(df),
        "eligible_rows": len(subset),
        "excluded_rows": len(df) - len(subset),
        "reason_counts_may_overlap": reasons,
        "policy": "complete supported inputs; exclude invalids and exact development overlaps",
    }
    return subset, validate_features(subset[columns], mode, False), binary_target(subset.num), eligibility


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--source", choices=["uci-original"], default="uci-original")
    args = p.parse_args()
    if args.download:
        download()
    if args.audit or not args.download:
        audit()
