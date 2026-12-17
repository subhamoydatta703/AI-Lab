"""Nested evaluation and one-time external scoring with persistent audit records."""

import argparse
import pickle
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from common import ROOT, code_hashes, environment, load_config, read_json, run_paths, sha256, write_json
from data_prep import audit, development_data, external_data, feature_groups, verify_snapshot
from metrics import (
    bootstrap_intervals,
    classification_metrics,
    mean_repeat_metrics,
    select_candidate,
    wilson_interval,
)
from modeling import candidate_configurations, make_estimator, positive_scores
from schema import MODES
from selection import select_model
from splitting import make_splits


def freeze_protocol(config, report_dir, df, X, y):
    protocol = {
        "config": config,
        "data_hashes": verify_snapshot()["sha256"],
        "environment": environment(),
        "code_hashes": code_hashes(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation": "repeated nested CV; historical Cleveland use acknowledged",
    }
    if (report_dir / "protocol.json").exists():
        old = read_json(report_dir / "protocol.json")
        if old["config"] != config or old["data_hashes"] != protocol["data_hashes"]:
            raise ValueError("Frozen run has different config/data; choose another run ID")
        for module in ("modeling.py", "features.py", "schema.py", "selection.py", "splitting.py"):
            if old["code_hashes"][module] != protocol["code_hashes"][module]:
                raise ValueError(f"Training implementation changed ({module}); use a new run ID")
        return read_json(report_dir / "candidate_configurations.json"), read_json(report_dir / "splits.json")
    report_dir.mkdir(parents=True, exist_ok=True)
    candidates = candidate_configurations(config)
    splits = []
    # Union duplicate groups from both modes by using reduced-mode groups for both.
    groups = feature_groups(df, "reduced").to_numpy()
    for repeat, seed in enumerate(config["seeds"]):
        for fold, (tr, te) in enumerate(make_splits(X, y, config["outer_folds"], seed, groups)):
            inner = make_splits(
                X.iloc[tr][MODES["reduced"]], y.iloc[tr], config["inner_folds"], seed, groups[tr]
            )
            splits.append(
                {
                    "repeat": repeat,
                    "seed": seed,
                    "fold": fold,
                    "train": tr.tolist(),
                    "test": te.tolist(),
                    "train_ids": df.row_id.iloc[tr].tolist(),
                    "test_ids": df.row_id.iloc[te].tolist(),
                    "inner": [{"train": a.tolist(), "validation": b.tolist()} for a, b in inner],
                }
            )
    write_json(report_dir / "protocol.json", protocol)
    write_json(report_dir / "candidate_configurations.json", candidates)
    write_json(report_dir / "splits.json", splits)
    write_json(report_dir / "data_audit.json", audit())
    for cohort_df in (df,):
        cohort_df.to_csv(ROOT / "data" / "processed" / "cleveland.csv", index=False)
    return candidates, splits


def prediction_frame(df, y, scores, threshold, mode, split, groups, candidate_id):
    return pd.DataFrame(
        {
            "row_id": df.row_id.to_numpy(),
            "group_id": groups,
            "mode": mode,
            "repeat": split["repeat"],
            "fold": split["fold"],
            "y": np.asarray(y),
            "score": scores,
            "threshold": threshold,
            "prediction": (scores >= threshold).astype(int),
            "candidate_id": candidate_id,
            "sex": df.sex.to_numpy(),
            "age": df.age.to_numpy(),
        }
    )


def nested_evaluation(config, run_id):
    report_dir, _ = run_paths(run_id)
    df, X, y = development_data()
    candidates, splits = freeze_protocol(config, report_dir, df, X, y)
    for mode, columns in MODES.items():
        for s in splits:
            name = f"{mode}-r{s['repeat']}-f{s['fold']}"
            cache = report_dir / "folds" / name
            if (cache / "complete.json").exists():
                print(f"Using completed {name}", flush=True)
                continue
            print(
                f"Evaluating {name}: {len(candidates)} frozen candidates, training rows={len(s['train'])}",
                flush=True,
            )
            tr, te = s["train"], s["test"]
            inner = [(np.array(i["train"]), np.array(i["validation"])) for i in s["inner"]]
            winner, rows, tables = select_model(
                X.iloc[tr][columns], y.iloc[tr], mode, config, candidates, s["seed"], inner
            )
            # Selection is now complete. Only below this line are outer scores computed.
            model = make_estimator(winner, mode, config).fit(X.iloc[tr][columns], y.iloc[tr])
            cache.mkdir(parents=True, exist_ok=True)
            scores = positive_scores(model, X.iloc[te][columns])
            groups = feature_groups(df.iloc[te], "reduced").to_numpy()
            pred = prediction_frame(
                df.iloc[te], y.iloc[te], scores, winner["threshold"], mode, s, groups, winner["id"]
            )
            pred.to_csv(cache / "predictions.csv", index=False)
            metrics = classification_metrics(y.iloc[te], scores, winner["threshold"])
            default = classification_metrics(y.iloc[te], scores)
            training = classification_metrics(
                y.iloc[tr], positive_scores(model, X.iloc[tr][columns]), winner["threshold"]
            )
            family_results = {}
            for family in config["family_order"]:
                best = select_candidate([r for r in rows if r["family"] == family], config)
                if best["id"] == winner["id"]:
                    fam_scores = scores
                else:
                    fam_model = make_estimator(best, mode, config).fit(X.iloc[tr][columns], y.iloc[tr])
                    fam_scores = positive_scores(fam_model, X.iloc[te][columns])
                family_results[family] = {
                    "candidate": best,
                    "metrics": classification_metrics(y.iloc[te], fam_scores, best["threshold"]),
                }
            baselines = {}
            for strategy in ("most_frequent", "stratified", "constant"):
                dummy = DummyClassifier(
                    strategy=strategy, constant=1 if strategy == "constant" else None, random_state=s["seed"]
                ).fit(np.zeros((len(tr), 1)), y.iloc[tr])
                dummy_scores = positive_scores(dummy, np.zeros((len(te), 1)))
                baselines[strategy] = classification_metrics(y.iloc[te], dummy_scores)
            pd.DataFrame(rows).to_csv(cache / "selection.csv", index=False)
            pd.concat(tables).to_csv(
                cache / "thresholds.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
            )
            write_json(
                cache / "complete.json",
                {
                    "winner": winner,
                    "selected": metrics,
                    "default_0_5": default,
                    "training": training,
                    "families": family_results,
                    "baselines": baselines,
                    "repeat": s["repeat"],
                    "fold": s["fold"],
                    "mode": mode,
                },
            )
            write_json(report_dir / "progress.json", {"last_completed": name})
            print(
                f"  {winner['id']}: accuracy={metrics['accuracy']:.3f}, recall={metrics['recall']:.3f}, specificity={metrics['specificity']:.3f}",
                flush=True,
            )
    summarize_internal(report_dir, config)


def summarize_internal(report_dir, config):
    all_predictions, all_selection, all_thresholds, fold_rows = [], [], [], []
    output = {}
    for mode in MODES:
        dirs = sorted((report_dir / "folds").glob(f"{mode}-*"))
        expected = config["outer_folds"] * len(config["seeds"])
        if len(dirs) != expected or any(not (d / "complete.json").exists() for d in dirs):
            raise ValueError("Nested evaluation incomplete")
        predictions = pd.concat(
            [pd.read_csv(d / "predictions.csv", dtype={"group_id": str}) for d in dirs], ignore_index=True
        )
        all_predictions.append(predictions)
        selected_folds = []
        families = {family: [] for family in config["family_order"]}
        baselines = {name: [] for name in ("most_frequent", "stratified", "constant")}
        for d in dirs:
            result = read_json(d / "complete.json")
            selected_folds.append(result)
            fold_rows.append(
                {
                    "mode": mode,
                    "repeat": result["repeat"],
                    "fold": result["fold"],
                    "candidate_id": result["winner"]["id"],
                    "threshold": result["winner"]["threshold"],
                    **{k: v for k, v in result["selected"].items() if not isinstance(v, (dict, list))},
                }
            )
            for family in families:
                families[family].append(result["families"][family]["metrics"])
            for name in baselines:
                baselines[name].append(result["baselines"][name])
            for filename, collector in (
                ("selection.csv", all_selection),
                ("thresholds.csv.gz", all_thresholds),
            ):
                source = d / filename
                if not source.exists() and filename.endswith(".gz"):
                    source = d / filename[:-3]  # Read historical uncompressed fold records too.
                table = pd.read_csv(source)
                table["mode"], table["repeat"], table["fold"] = mode, result["repeat"], result["fold"]
                collector.append(table)

        def numeric_mean(records):
            return {
                k: float(np.mean([r[k] for r in records if r.get(k) is not None]))
                for k in (
                    "accuracy",
                    "recall",
                    "specificity",
                    "precision",
                    "f1",
                    "f2",
                    "roc_auc",
                    "average_precision",
                    "brier",
                )
                if any(r.get(k) is not None for r in records)
            }

        repeats = {
            str(r): classification_metrics(g.y, g.score, predictions=g.prediction)
            for r, g in predictions.groupby("repeat")
        }
        default = predictions.copy()
        default["prediction"] = (default.score >= 0.5).astype(int)
        bands = {}
        for band, mask in (
            ("low", predictions.score < 0.2),
            ("medium", (predictions.score >= 0.2) & (predictions.score < 0.8)),
            ("high", predictions.score >= 0.8),
        ):
            per_repeat = []
            for r in sorted(predictions.repeat.unique()):
                g = predictions[mask & (predictions.repeat == r)]
                per_repeat.append(
                    {
                        "repeat": int(r),
                        "n": len(g),
                        "disease_share": float(g.y.mean()) if len(g) else None,
                        "wilson95": wilson_interval(int(g.y.sum()), len(g)),
                    }
                )
            bands[band] = per_repeat
        subgroups = {}
        for name, mask in {
            "sex_0": predictions.sex == 0,
            "sex_1": predictions.sex == 1,
            "age_lt50": predictions.age < 50,
            "age_50_64": (predictions.age >= 50) & (predictions.age < 65),
            "age_ge65": predictions.age >= 65,
        }.items():
            subgroups[name] = {
                str(r): classification_metrics(g.y, g.score, predictions=g.prediction)
                for r, g in predictions[mask].groupby("repeat")
            }
        output[mode] = {
            "mean_repeat_metrics": mean_repeat_metrics(predictions),
            "per_repeat": repeats,
            "default_0_5": mean_repeat_metrics(default),
            "conditional_cluster_bootstrap95": bootstrap_intervals(predictions, config["bootstrap_samples"]),
            "fold_mean": numeric_mean([r["selected"] for r in selected_folds]),
            "fold_std": {
                k: float(np.std([r["selected"][k] for r in selected_folds]))
                for k in ("accuracy", "recall", "specificity")
            },
            "training_fold_mean": numeric_mean([r["training"] for r in selected_folds]),
            "families_descriptive_fold_mean": {f: numeric_mean(v) for f, v in families.items()},
            "baselines_fold_mean": {f: numeric_mean(v) for f, v in baselines.items()},
            "illustrative_bands_not_clinical": bands,
            "subgroups_descriptive": subgroups,
            "selection_target_misses": sum(r["winner"]["status"] != "feasible" for r in selected_folds),
            "limitation": "Repeated CV records are not independent patients. Intervals condition on these fitted runs.",
        }
    pd.concat(all_predictions).to_csv(report_dir / "outer_predictions.csv", index=False)
    pd.concat(all_selection).to_csv(report_dir / "experiments.csv", index=False)
    pd.concat(all_thresholds).to_csv(
        report_dir / "threshold_tables.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.DataFrame(fold_rows).to_csv(report_dir / "fold_metrics.csv", index=False)
    write_json(report_dir / "internal_metrics.json", output)
    from reporting import plots

    plots(report_dir)
    print("Nested evaluation complete.", flush=True)


def evaluate_external(config, run_id):
    report_dir, artifact_dir = run_paths(run_id)
    if (report_dir / "external_metrics.json").exists():
        print("Preserving completed external evaluation; results have already been inspected.")
        return
    df, _, _ = development_data()
    # Record artifact hashes before looking at external outcomes.
    write_json(
        report_dir / "external_model_freeze.json",
        {
            "artifact_hashes": {mode: sha256(artifact_dir / f"{mode}_model.pkl") for mode in MODES},
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "policy": config["external_policy"],
        },
    )
    results, predictions = {}, []
    for mode in MODES:
        with (artifact_dir / f"{mode}_model.pkl").open("rb") as f:
            artifact = pickle.load(f)
        results[mode] = {}
        for cohort in ("hungarian", "switzerland", "va"):
            subset, X, y, eligibility = external_data(cohort, mode, df)
            record = {"eligibility": eligibility}
            if len(subset):
                scores = positive_scores(artifact["model"], X)
                threshold = artifact["metadata"]["threshold"]
                pred = prediction_frame(
                    subset,
                    y,
                    scores,
                    threshold,
                    mode,
                    {"repeat": 0, "fold": 0},
                    feature_groups(subset, mode).to_numpy(),
                    artifact["metadata"]["candidate"]["id"],
                )
                pred["cohort"] = cohort
                predictions.append(pred)
                record["selected"] = classification_metrics(y, scores, threshold)
                record["default_0_5"] = classification_metrics(y, scores)
                record["bootstrap95"] = bootstrap_intervals(pred, config["bootstrap_samples"])
                tn, fp, fn, tp = np.array(record["selected"]["confusion_matrix"]).ravel()
                record["recall_wilson95"] = wilson_interval(int(tp), int(tp + fn))
                record["specificity_wilson95"] = wilson_interval(int(tn), int(tn + fp))
                record["limitation"] = (
                    "Complete-input subset; missingness exclusions can introduce selection bias. Small samples limit inference."
                )
            else:
                record["not_scored_reason"] = (
                    "No complete, valid, non-overlapping records for this input mode"
                )
            results[mode][cohort] = record
            print(
                f"External {mode}/{cohort}: {len(subset)}/{eligibility['source_rows']} eligible", flush=True
            )
    if predictions:
        pd.concat(predictions).to_csv(report_dir / "external_predictions.csv", index=False)
    write_json(report_dir / "external_metrics.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--run-id")
    p.add_argument("--nested-cv", action="store_true")
    p.add_argument("--external", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--diagnostics", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    run_id = args.run_id or cfg["run_id"]
    if args.nested_cv:
        nested_evaluation(cfg, run_id)
    if args.external:
        evaluate_external(cfg, run_id)
    if args.diagnostics:
        from diagnostics import run_diagnostics

        run_diagnostics(cfg, run_id)
    if args.report:
        from reporting import write_reports

        write_reports(cfg, run_id)
    if not any((args.nested_cv, args.external, args.report, args.diagnostics)):
        p.error("Choose --nested-cv, --external, --diagnostics, or --report")
