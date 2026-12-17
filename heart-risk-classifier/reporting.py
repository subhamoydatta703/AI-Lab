"""Generate plots, report and model card exclusively from persisted experiment evidence."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/heart-mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from common import read_json, run_paths, write_json
from data_prep import development_data
from schema import MODES


def plots(report_dir):
    folder = report_dir / "figures"
    folder.mkdir(exist_ok=True)
    frame = pd.read_csv(report_dir / "outer_predictions.csv")
    metrics = read_json(report_dir / "internal_metrics.json")
    for mode in MODES:
        # One prediction per patient for these illustrations; repeated results remain in CSV/JSON.
        g = frame[(frame["mode"] == mode) & (frame.repeat == 0)]
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        fpr, tpr, _ = roc_curve(g.y, g.score)
        axes[0, 0].plot(fpr, tpr)
        axes[0, 0].plot([0, 1], [0, 1], "--", color="gray")
        axes[0, 0].set(xlabel="False-positive rate", ylabel="Recall", title="ROC (outer predictions)")
        precision, recall, _ = precision_recall_curve(g.y, g.score)
        axes[0, 1].plot(recall, precision)
        axes[0, 1].axhline(g.y.mean(), linestyle="--", color="gray")
        axes[0, 1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
        observed, predicted = calibration_curve(g.y, g.score, n_bins=5, strategy="uniform")
        axes[0, 2].plot(predicted, observed, "o-")
        axes[0, 2].plot([0, 1], [0, 1], "--", color="gray")
        axes[0, 2].set(
            xlabel="Mean model score", ylabel="Observed disease share", title="Reliability (5 bins)"
        )
        cm = np.array(metrics[mode]["per_repeat"]["0"]["confusion_matrix"])
        axes[1, 0].imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                axes[1, 0].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=15)
        axes[1, 0].set(
            xticks=[0, 1],
            yticks=[0, 1],
            xlabel="Predicted class",
            ylabel="True class",
            title="Operating decisions",
        )
        from metrics import threshold_table

        table = threshold_table(g.y, g.score)
        for col in ("accuracy", "recall", "specificity"):
            axes[1, 1].plot(table.threshold, table[col], label=col)
        axes[1, 1].set(
            xlabel="Illustrative common threshold",
            ylabel="Metric",
            title="Descriptive trade-off (not retuned)",
        )
        axes[1, 1].legend()
        for label in (0, 1):
            axes[1, 2].hist(
                g[g.y == label].score, bins=np.linspace(0, 1, 11), alpha=0.5, label=f"Class {label}"
            )
        axes[1, 2].set(xlabel="Model score", ylabel="Patients", title="Score distribution")
        axes[1, 2].legend()
        fig.suptitle(f"{mode.capitalize()} mode · nested CV repeat 1 · {len(g)} records")
        fig.tight_layout()
        fig.savefig(folder / f"{mode}_evaluation.png", dpi=160)
        plt.close(fig)
        bins = pd.cut(g.score, np.linspace(0, 1, 6), include_lowest=True)
        calibration = (
            g.assign(bin=bins)
            .groupby("bin", observed=False)
            .agg(n=("y", "size"), mean_score=("score", "mean"), disease_share=("y", "mean"))
            .reset_index()
        )
        calibration.to_csv(report_dir / f"{mode}_calibration_bins.csv", index=False)


def pct(value):
    return "not estimable" if value is None else f"{value:.1%}"


def metric_table(internal):
    text = "| Mode | Accuracy | Recall | Specificity | Precision | F1 | F2 | ROC-AUC | AP | Brier |\n"
    text += "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    for mode, result in internal.items():
        m = result["mean_repeat_metrics"]
        text += f"| {mode} | " + " | ".join(
            pct(m[k]) for k in ("accuracy", "recall", "specificity", "precision", "f1", "f2")
        )
        text += f" | {m['roc_auc']:.3f} | {m['average_precision']:.3f} | {m['brier']:.3f} |\n"
    return text


def demo_examples(report_dir):
    df, _, _ = development_data()
    pred = pd.read_csv(report_dir / "outer_predictions.csv")
    examples = []
    for mode in MODES:
        group = pred[(pred["mode"] == mode) & (pred.repeat == 0)]
        for y, prediction, name in (
            (0, 0, "true negative"),
            (1, 1, "true positive"),
            (0, 1, "false positive"),
            (1, 0, "false negative"),
        ):
            subset = group[(group.y == y) & (group.prediction == prediction)].sort_values("row_id")
            if subset.empty:
                continue
            r = subset.iloc[0]
            source = df[df.row_id == r.row_id].iloc[0]
            inputs = {c: float(source[c]) for c in MODES[mode] if pd.notna(source[c])}
            if len(inputs) != len(MODES[mode]):
                continue
            examples.append(
                {
                    "description": f"{mode} {name} · {r.row_id}",
                    "inputs": inputs,
                    "historical_outer_decision": {
                        "true_class": y,
                        "prediction": prediction,
                        "score": float(r.score),
                        "threshold": float(r.threshold),
                    },
                    "note": "Final refit may predict differently; the displayed outcome name describes outer CV only.",
                }
            )
    write_json(report_dir / "demo_examples.json", examples)
    return examples


def write_reports(config, run_id):
    report_dir, artifacts = run_paths(run_id)
    internal = read_json(report_dir / "internal_metrics.json")
    external = (
        read_json(report_dir / "external_metrics.json")
        if (report_dir / "external_metrics.json").exists()
        else {}
    )
    metadata = read_json(artifacts / "model_metadata.json")
    diagnostics = (
        read_json(report_dir / "diagnostics.json") if (report_dir / "diagnostics.json").exists() else {}
    )
    table = metric_table(internal)
    lines = [
        "# Heart Risk Classifier — final experiment report\n",
        f"Run: `{run_id}`. Generated from stored predictions and metrics; no manually substituted scores.\n",
        "## Abstract\n",
        "A local educational application classifies recorded coronary disease presence from the original UCI Cleveland data. Two input modes are evaluated using a fixed search budget, training-only preprocessing and calibration, and repeated nested cross-validation. Separate UCI centers are evaluated only on compatible complete-input subsets. The application explains the exact fitted score with SHAP. This is not future-event risk prediction or clinical validation.\n",
        "## Data and methodology\n",
        "The primary dataset contains 303 records (139 positive, 164 negative), 13 predictors, and six missing feature cells. Labels 1–4 are mapped to positive; label 0 to negative. The full mode uses 13 predictors; reduced mode excludes fluoroscopy (`ca`) and thallium (`thal`). Source bytes and SHA-256 hashes are preserved under `data/`. The primary dataset has no exact feature duplicates in either mode.\n",
        "Two predeclared 5-fold outer runs use seeds 42 and 137. Each outer-training partition evaluates a frozen list of up to 12 configurations per family through 4-fold inner OOF predictions. All imputers, transforms, engineering, and 3-fold sigmoid calibration are fitted inside the appropriate training partitions. The families are Logistic Regression, Random Forest, RBF SVM, and Gradient Boosting.\n",
        "Inner selection maximizes accuracy subject to recall ≥0.90 and specificity ≥0.60, allowing the predeclared 0.01 accuracy tolerance for simpler models. If no configuration is feasible, the recorded fallback maximizes F2 subject to the specificity floor. Outer labels never set thresholds or select configurations. Default-threshold results are also retained. The historical prototype already used Cleveland, so this is internal evaluation of a revised procedure, not an independent new clinical study.\n",
        "## Internal held-out results\n",
        table,
        "Values above are the mean of per-repeat pooled metrics. Each repeat evaluates each of the same 303 patients once; 606 repeated predictions are not 606 independent patients.\n",
    ]
    for mode, r in internal.items():
        lines += [
            f"### {mode.capitalize()} mode\n",
            f"Accuracy above 90%: **{'met' if r['mean_repeat_metrics']['accuracy'] > 0.90 else 'not met'}**. "
            f"Outer mean recall ≥90%: **{'met' if r['mean_repeat_metrics']['recall'] >= 0.90 else 'not met'}**. "
            f"Inner selection target misses: {r['selection_target_misses']}.\n",
            "| Metric | Conditional cluster-bootstrap 95% interval |\n| --- | --- |\n",
        ]
        for k in ("accuracy", "recall", "specificity", "precision", "roc_auc"):
            interval = r["conditional_cluster_bootstrap95"].get(k)
            lines.append(
                f"| {k} | {pct(interval[0])}–{pct(interval[1])} |\n"
                if interval
                else f"| {k} | not estimable |\n"
            )
        lines += [
            "\nThese intervals preserve patient groups across repeats and condition on the fitted runs; they do not capture all model-selection or training uncertainty. Fold standard deviations are descriptive, not confidence intervals.\n",
            "| Repeat | TN | FP | FN | TP |\n| --- | ---: | ---: | ---: | ---: |\n",
        ]
        for repeat, m in r["per_repeat"].items():
            (tn, fp), (fn, tp) = m["confusion_matrix"]
            lines.append(f"| {int(repeat) + 1} | {tn} | {fp} | {fn} | {tp} |\n")
        d = r["default_0_5"]
        lines.append(
            f"\nAt 0.50: accuracy {pct(d['accuracy'])}, recall {pct(d['recall'])}, specificity {pct(d['specificity'])}.\n"
        )
        lines.append(f"\n![{mode} evaluation](figures/{mode}_evaluation.png)\n")
        lines += [
            "\nFamily comparisons below are descriptive fold means and did not replace the nested selection rule.\n",
            "| Family | Accuracy | Recall | Specificity | Brier |\n| --- | ---: | ---: | ---: | ---: |\n",
        ]
        for family, m in r["families_descriptive_fold_mean"].items():
            lines.append(
                f"| {family} | {pct(m['accuracy'])} | {pct(m['recall'])} | {pct(m['specificity'])} | {m['brier']:.3f} |\n"
            )
        lines.append(
            "\nDummy references (default threshold):\n\n| Strategy | Accuracy | Recall | Specificity |\n| --- | ---: | ---: | ---: |\n"
        )
        for strategy, m in r["baselines_fold_mean"].items():
            lines.append(
                f"| {strategy} | {pct(m['accuracy'])} | {pct(m['recall'])} | {pct(m['specificity'])} |\n"
            )
    lines += [
        "\n## Separate-center results\n",
        "The model files and thresholds were frozen before external performance scoring. Only complete, supported measurements were eligible. Missing measurements, nonpositive pressure/cholesterol/heart rate, unsupported values, and exact development overlaps were excluded and counted. Reason counts may overlap. This conservative policy can introduce selection bias and does not validate performance on excluded patients.\n",
        "| Mode | Center | Eligible / source | Accuracy | Recall | Specificity |\n| --- | --- | ---: | ---: | ---: | ---: |\n",
    ]
    for mode, cohorts in external.items():
        for cohort, r in cohorts.items():
            e, m = r["eligibility"], r.get("selected", {})
            lines.append(
                f"| {mode} | {cohort} | {e['eligible_rows']}/{e['source_rows']} | {pct(m.get('accuracy'))} | {pct(m.get('recall'))} | {pct(m.get('specificity'))} |\n"
            )
    lines.append(
        "\nExternal confidence intervals, denominators, and exclusion reasons are in `external_metrics.json`. Small or single-class eligible cohorts cannot establish robust generalization. Switzerland has zero recorded cholesterol in every row and is incompatible with these input requirements; these are not treated as measured cholesterol values.\n"
    )
    lines += [
        "\n## Final fitted demonstration models\n",
        "These are refitted on all Cleveland development records after the nested evaluation. Their inner selection figures are development evidence, not new held-out performance.\n",
        "| Mode | Configuration | Threshold | Selection status |\n| --- | --- | ---: | --- |\n",
    ]
    for mode, meta in metadata.items():
        lines.append(
            f"| {mode} | {meta['candidate']['id']} | {meta['threshold']:.4f} | {meta['selection_status']} |\n"
        )
    lines += [
        "\n## Overfitting, calibration, and error analysis\n",
        "Training/outer gaps, all hyperparameter selections, and threshold variation are preserved in fold records. Reliability plots and five-bin calibration counts show probability quality; a lower Brier score alone does not establish calibration. SHAP describes model associations rather than medical causation. Score bands remain disabled; illustrative 0.20/0.80 band summaries are exploratory and are not clinical categories.\n",
    ]
    if diagnostics:
        for mode, d in diagnostics.items():
            s = d["shuffled_labels"]["outer_metrics"]
            lines.append(
                f"\n{mode.capitalize()} label-shuffle diagnostic: held-out accuracy {pct(s['accuracy'])}, ROC-AUC {s['roc_auc']:.3f}. This single shuffled run is a leakage sanity check, not a formal permutation significance test.\n"
            )
            lines.append(f"\n![{mode} learning curves](figures/{mode}_learning_curve.png)\n")
    lines += [
        "\nSubgroup results by recorded sex and prespecified age groups are in `internal_metrics.json`, with repeat-specific class counts. Small groups and broad uncertainty preclude fairness or safety claims. False positives and negatives remain in the report; legitimate difficult records were not removed to improve scores.\n",
        "## Limitations and future work\n",
        "Small historical referral cohorts, missing specialized tests, selection bias in complete-case external subsets, and absent patient identifiers limit interpretation. Exact feature grouping cannot rule out every repeated individual. More representative prospective data and independent validation are needed before any clinical use. Further algorithm searches after seeing these results would be new exploratory work and need new confirmation data. No accuracy ceiling or guaranteed 90% performance is claimed.\n",
        "## Reproduction\n",
        "From the project folder, install Python 3.12 and `requirements-lock.txt`, then run:\n\n```bash\npython data_prep.py --audit\npython -m pytest -q\npython evaluate.py --nested-cv\npython train.py --fit-final\npython evaluate.py --external\npython evaluate.py --diagnostics\npython evaluate.py --report\nstreamlit run app.py\n```\n",
        "The included run resumes completed folds and preserves final/external artifacts. For a fresh reproduction, copy `config.json`, change only its `run_id`, and pass that config to every training/evaluation command. Protocol, exact environment, code hashes, data hashes, partitions, candidates, thresholds, and patient predictions are saved.\n",
        "## Verified supporting references\n",
        "- [UCI Heart Disease and original variable definitions](https://archive.ics.uci.edu/dataset/45/heart+disease). Dataset attribution is in `data/README.md`.\n",
        "- [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).\n",
        "- [Nested versus non-nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).\n",
        "- [Decision-threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html).\n",
        "- [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html).\n",
        "- [SHAP model-callable interface](https://shap.readthedocs.io/en/latest/generated/shap.Explainer.html).\n",
        "The supplied Scientific Reports comparison is marked [retracted by the publisher](https://www.nature.com/articles/s41598-025-93675-1), and was excluded as supporting evidence. Other supplied domain papers were not used to assert performance because their full methods and publication status have not all been verified.\n",
    ]
    (report_dir / "FINAL_REPORT.md").write_text("\n".join(lines))
    card = [
        "# Model card\n",
        f"Run `{run_id}`\n",
        "**Use:** college education and local demonstration of coronary disease-presence classification. **Not intended for:** diagnosis, treatment decisions, population screening, or future-event risk estimation.\n",
        "**Data:** original UCI Cleveland, 303 patients; no synthetic data or oversampling. Historical clinical referral population, not a representative modern general population.\n",
        "**Inputs:** original UCI coding; full 13 inputs or reduced 11 inputs without `ca`/`thal`. Reduced mode still requires exercise-test measurements. Missing source cells are imputed within training; user-required measurements cannot be invented.\n",
        "**Selection:** fixed bounded search, repeated nested CV, recall target 0.90 and specificity floor 0.60; neither is a medically validated requirement.\n",
        table,
        "**Uncertainty and external evidence:** see `FINAL_REPORT.md` and JSON results, including eligibility exclusions. No generalization guarantee.\n",
        "**Explanations:** permutation SHAP on the complete saved positive-score function, including calibration, with 40 training background rows. Model-score associations are not causal effects.\n",
        "**Presentation:** illustrative score bands disabled by default. A low score does not rule out disease.\n",
        "**Privacy:** entered app measurements are not stored. Only public de-identified benchmark data and its row IDs are retained in evaluation records.\n",
        "**Reproducibility:** exact Python/package versions, dataset hashes, fitted artifact hashes and configuration in adjacent files. Trusted local pickle files only.\n",
    ]
    (report_dir / "MODEL_CARD.md").write_text("\n".join(card))
    demo_examples(report_dir)
    print(f"Wrote final report and model card to {report_dir}")
