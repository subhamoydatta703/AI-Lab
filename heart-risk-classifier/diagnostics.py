"""Development diagnostics; these do not choose models or replace held-out metrics."""

import numpy as np
from sklearn.model_selection import train_test_split

from common import read_json, run_paths, write_json
from data_prep import development_data
from metrics import classification_metrics
from modeling import make_estimator, positive_scores
from schema import MODES
from selection import select_model


def run_diagnostics(config, run_id):
    folder, _ = run_paths(run_id)
    if (folder / "diagnostics.json").exists():
        print("Preserving completed diagnostic results")
        return
    _, X, y = development_data()
    split = read_json(folder / "splits.json")[0]
    tr, te = np.array(split["train"]), np.array(split["test"])
    candidates = read_json(folder / "candidate_configurations.json")
    results = {}
    for mode, columns in MODES.items():
        print(f"Diagnostics: {mode}", flush=True)
        winner = read_json(folder / "folds" / f"{mode}-r0-f0" / "complete.json")["winner"]
        curves = []
        for fraction in (0.35, 0.55, 0.75, 1.0):
            subset = (
                tr
                if fraction == 1
                else train_test_split(tr, train_size=fraction, stratify=y.iloc[tr], random_state=2026)[0]
            )
            model = make_estimator(winner, mode, config).fit(X.iloc[subset][columns], y.iloc[subset])
            curves.append(
                {
                    "training_rows": len(subset),
                    "training": classification_metrics(
                        y.iloc[subset], positive_scores(model, X.iloc[subset][columns]), winner["threshold"]
                    ),
                    "validation": classification_metrics(
                        y.iloc[te], positive_scores(model, X.iloc[te][columns]), winner["threshold"]
                    ),
                }
            )
        # Shuffling happens before all selection in this diagnostic, with the original outer split fixed.
        rng = np.random.default_rng(2026)
        shuffled = y.copy()
        shuffled.iloc[:] = rng.permutation(y.to_numpy())
        selected, _, _ = select_model(X.iloc[tr][columns], shuffled.iloc[tr], mode, config, candidates, 2026)
        model = make_estimator(selected, mode, config).fit(X.iloc[tr][columns], shuffled.iloc[tr])
        shuffle_metrics = classification_metrics(
            shuffled.iloc[te], positive_scores(model, X.iloc[te][columns]), selected["threshold"]
        )
        results[mode] = {
            "learning_curve": curves,
            "learning_curve_limitation": "Fixed development configuration, first outer partition; descriptive, no further model selection.",
            "shuffled_labels": {
                "candidate": selected,
                "outer_metrics": shuffle_metrics,
                "limitation": "Single leakage sanity check, not a formal permutation test.",
            },
        }
        from reporting import plt

        fig, ax = plt.subplots(figsize=(7, 4))
        for group, name in (("training", "Training"), ("validation", "Validation")):
            ax.plot(
                [r["training_rows"] for r in curves], [r[group]["accuracy"] for r in curves], "o-", label=name
            )
        ax.set(
            xlabel="Training records",
            ylabel="Accuracy",
            ylim=(0, 1),
            title=f"{mode.capitalize()}: descriptive learning curve",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / "figures" / f"{mode}_learning_curve.png", dpi=160)
        plt.close(fig)
        print(
            f"  shuffled accuracy={shuffle_metrics['accuracy']:.3f}, AUC={shuffle_metrics['roc_auc']:.3f}",
            flush=True,
        )
    write_json(folder / "diagnostics.json", results)
