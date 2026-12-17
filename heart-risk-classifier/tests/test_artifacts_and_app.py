"""Integration checks against the actual saved run; skip only before a run exists."""

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from common import ROOT, read_json, run_paths
from metrics import classification_metrics
from predict import current_run_id, load_artifact, predict_patient


@pytest.fixture
def completed_run():
    if not (ROOT / "artifacts" / "current.json").exists():
        pytest.skip("Run training to enable saved-model integration tests")
    return current_run_id()


def test_predictions_reproduce_every_headline(completed_run):
    reports, _ = run_paths(completed_run)
    frame = pd.read_csv(reports / "outer_predictions.csv")
    internal = read_json(reports / "internal_metrics.json")
    for mode, result in internal.items():
        for repeat, group in frame[frame["mode"] == mode].groupby("repeat"):
            assert len(group) == group.row_id.nunique() == 303
            computed = classification_metrics(group.y, group.score, predictions=group.prediction)
            stored = result["per_repeat"][str(repeat)]
            assert computed["confusion_matrix"] == stored["confusion_matrix"]
            for metric in ("accuracy", "recall", "specificity", "precision", "roc_auc", "brier"):
                assert computed[metric] == pytest.approx(stored[metric], abs=1e-12)


def test_saved_modes_and_explanations_work(completed_run):
    from explain import explain_patient

    reports, _ = run_paths(completed_run)
    examples = read_json(reports / "demo_examples.json")
    for mode in ("full", "reduced"):
        raw = next(e["inputs"] for e in examples if e["description"].startswith(mode))
        artifact = load_artifact(mode, completed_run)
        result = predict_patient(raw, completed_run)
        reversed_raw = dict(reversed(list(raw.items())))
        assert predict_patient(reversed_raw, completed_run) == result
        explanation = explain_patient(artifact, raw, permutations=1)
        assert explanation["score"] == pytest.approx(result["score"])
        assert explanation["additivity_residual"] < 1e-6


def test_app_rejects_empty_measurements(completed_run):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception
    app.button(key="generate_assessment").click().run()
    assert not app.exception
    assert app.error
    assert "unknown" not in app.error[0].value.lower()
    assert "required" not in app.error[0].value.lower()


@pytest.mark.parametrize("mode", ["full", "reduced"])
def test_app_predicts_each_mode(completed_run, mode):
    reports, _ = run_paths(completed_run)
    examples = read_json(reports / "demo_examples.json")
    index = next(i + 1 for i, e in enumerate(examples) if e["description"].startswith(mode))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.selectbox(key="example_selection").select(index).run()
    app.button(key="generate_assessment").click().run()
    assert not app.exception
    assert not app.error
    assert len(app.metric) == 1
    assert app.metric[0].label == "Estimated model score"
    assert not any("Explanation unavailable" in w.value for w in app.warning)


def test_app_predicts_manual_form_values(completed_run):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    values = {
        "input_age": 67,
        "input_sex": 0,
        "input_cp": 2,
        "input_trestbps": 106,
        "input_chol": 220,
        "input_fbs": 0,
        "input_restecg": 0,
        "input_thalach": 150,
        "input_exang": 0,
        "input_oldpeak": 2,
        "input_slope": 1,
        "input_ca": 3,
        "input_thal": 7,
    }
    categories = {
        "input_sex",
        "input_cp",
        "input_fbs",
        "input_restecg",
        "input_exang",
        "input_slope",
        "input_ca",
        "input_thal",
    }
    for key, value in values.items():
        widget = app.selectbox(key=key) if key in categories else app.number_input(key=key)
        widget.set_value(value)
    app.button(key="generate_assessment").click().run()
    assert not app.exception
    assert not app.error
    assert len(app.metric) == 1


def test_assessment_keeps_evaluation_figures_separate(completed_run):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception
    assert len(app.metric) == 0
    assert not app.dataframe
    app.button(key="nav_performance").click().run()
    assert not app.exception
    assert [m.label for m in app.metric] == ["Accuracy", "Recall", "Specificity", "Precision"]
    app.radio(key="performance_mode").set_value("reduced").run()
    assert not app.exception
    assert app.metric[0].value == "74.1%"
    app.button(key="nav_assessment").click().run()
    assert not app.exception
    assert len(app.metric) == 0


@pytest.mark.parametrize(
    "score,prediction,flag,explanation",
    [
        (0.30, 1, "Possible heart disease flagged", "a clinician would need to confirm it"),
        (
            0.20,
            0,
            "Heart disease not flagged by the model",
            "does not rule out coronary heart disease or confirm that the patient is healthy",
        ),
    ],
)
def test_result_flags_explain_existing_disease_without_claiming_health(
    completed_run, score, prediction, flag, explanation
):
    # A positive score below 50% must retain the saved threshold's positive decision.
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.session_state["assessment_result"] = {
        "score": score,
        "prediction": prediction,
        "threshold": 0.24,
        "mode": "full",
        "warnings": [],
        "selection_status": "feasible",
    }
    app.run()
    assert not app.exception
    assert any(item.value == flag for item in [*app.warning, *app.info])
    assert any(explanation in item.value for item in app.markdown)
    assert any("Decision threshold: 24.0%" in item.value for item in app.caption)
    assert any("does not predict" in item.value and "future" in item.value for item in app.caption)
    assert app.metric[0].value == f"{score:.1%}"


def test_project_report_is_not_exposed_in_app(completed_run):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not any(button.key == "nav_report" for button in app.button)
    app.session_state["workspace_page"] = "Project report"
    app.run()
    assert not app.exception
    assert app.session_state["workspace_page"] == "Assessment"
    assert not any(title.value == "Project report" for title in app.title)
    assert not any("Download project report" in str(widget) for widget in app.get("download_button"))


def test_example_change_clears_stale_result(completed_run):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.selectbox(key="example_selection").select(1).run()
    app.button(key="generate_assessment").click().run()
    assert not app.exception and len(app.metric) == 1
    app.selectbox(key="example_selection").select(0).run()
    assert not app.exception and len(app.metric) == 0
    assert app.number_input(key="input_age").value is None


def test_external_counts_and_freeze(completed_run):
    reports, artifacts = run_paths(completed_run)
    from common import sha256

    freeze = read_json(reports / "external_model_freeze.json")
    for mode, expected in freeze["artifact_hashes"].items():
        assert sha256(artifacts / f"{mode}_model.pkl") == expected
    for cohorts in read_json(reports / "external_metrics.json").values():
        for result in cohorts.values():
            eligible = result["eligibility"]["eligible_rows"]
            assert result["eligibility"]["source_rows"] == eligible + result["eligibility"]["excluded_rows"]
            if eligible:
                assert np.array(result["selected"]["confusion_matrix"]).sum() == eligible
            else:
                assert "not_scored_reason" in result


def test_corrupted_artifact_rejected(completed_run, tmp_path, monkeypatch):
    import predict
    from common import write_json

    _, folder = run_paths(completed_run)
    metadata = read_json(folder / "full_metadata.json")
    write_json(tmp_path / "full_metadata.json", metadata)
    (tmp_path / "full_model.pkl").write_bytes(b"corrupted")
    monkeypatch.setattr(predict, "run_paths", lambda run_id: (tmp_path, tmp_path))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_artifact("full", completed_run)


def test_incompatible_schema_rejected(completed_run, tmp_path, monkeypatch):
    import predict
    from common import write_json

    _, folder = run_paths(completed_run)
    metadata = read_json(folder / "full_metadata.json")
    metadata["schema_version"] = -1
    write_json(tmp_path / "full_metadata.json", metadata)
    monkeypatch.setattr(predict, "run_paths", lambda run_id: (tmp_path, tmp_path))
    with pytest.raises(ValueError, match="schema"):
        load_artifact("full", completed_run)


def test_tampered_source_snapshot_rejected(tmp_path, monkeypatch):
    import data_prep
    from common import write_json

    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "source.data").write_text("changed")
    write_json(tmp_path / "manifest.json", {"sha256": {"source.data": "originalhash"}})
    monkeypatch.setattr(data_prep, "DATA", tmp_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        data_prep.verify_snapshot()
