"""Professional assessment workspace; all predictions use the shared saved-model contract."""

import base64
import html

import altair as alt
import pandas as pd
import streamlit as st

import explain
from common import ROOT, read_json, run_paths
from predict import current_run_id, load_artifact, predict_patient
from schema import COLUMNS, LABELS, OPTIONS

st.set_page_config(
    page_title="Heart Risk · Assessment",
    page_icon=":material/cardiology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

UI = ROOT / "ui"
FIELD_LABELS = {
    **LABELS,
    "sex": "Recorded sex",
    "cp": "Chest-pain type",
    "restecg": "Resting ECG category",
    "chol": "Serum cholesterol (mg/dL)",
    "fbs": "Fasting blood sugar >120 mg/dL",
    "thalach": "Maximum heart rate (bpm)",
    "oldpeak": "ST depression (UCI scale)",
    "slope": "ST slope",
    "ca": "Fluoroscopy — vessel count",
    "thal": "Thallium stress test",
}
PLACEHOLDERS = {
    "age": "e.g. 54",
    "trestbps": "e.g. 140",
    "chol": "e.g. 240",
    "thalach": "e.g. 150",
    "oldpeak": "e.g. 1.5",
}


@st.cache_resource
def get_artifact(mode, run_id):
    return load_artifact(mode, run_id)


@st.cache_resource
def get_explainer(mode, run_id):
    return explain.make_explainer(get_artifact(mode, run_id))


def heart_icon():
    """Real Lucide library asset, not a hand-drawn icon approximation."""
    path = UI / "assets" / "heart-pulse.svg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{encoded}" alt="" class="heart-icon">'


def navigate(page):
    st.session_state["workspace_page"] = page


def choose_example(examples):
    selected = st.session_state["example_selection"]
    raw = examples[selected - 1]["inputs"] if selected else {}
    for c in COLUMNS:
        st.session_state[f"input_{c}"] = raw.get(c)
    st.session_state["assessment_draft"] = dict(raw)
    st.session_state.pop("assessment_result", None)
    st.session_state.pop("assessment_explanation", None)
    st.session_state.pop("assessment_error", None)


def load_example(index, examples):
    st.session_state["example_selection"] = index
    choose_example(examples)


def sidebar():
    with st.sidebar:
        st.markdown(f'<div class="brand">{heart_icon()}<span>Heart Risk</span></div>', unsafe_allow_html=True)
        for page, icon, key in (
            ("Assessment", "assignment", "assessment"),
            ("Model performance", "bar_chart", "performance"),
        ):
            st.button(
                page,
                key=f"nav_{key}",
                icon=f":material/{icon}:",
                type="primary" if st.session_state["workspace_page"] == page else "secondary",
                width="stretch",
                on_click=navigate,
                args=(page,),
            )
        st.markdown(
            """<div class="sidebar-note"><strong>Your local workspace</strong>
            <p>Measurements stay in this session. No assessment history is stored.</p>
            <span>Educational model · Not a diagnosis</span></div>""",
            unsafe_allow_html=True,
        )


def page_heading(title, subtitle, eyebrow="MEASUREMENTS TO MODEL INSIGHT"):
    st.markdown(f'<div class="eyebrow">{html.escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="page-subtitle">{html.escape(subtitle)}</p>', unsafe_allow_html=True)


def input_field(name):
    key = f"input_{name}"
    draft = st.session_state.get("assessment_draft", {})
    if key not in st.session_state:
        st.session_state[key] = draft.get(name)
    if name in OPTIONS:
        return st.selectbox(
            FIELD_LABELS[name],
            list(OPTIONS[name]),
            index=None,
            key=key,
            format_func=lambda value: OPTIONS[name][value],
            placeholder="Not available (optional)" if name in ("ca", "thal") else "Select a result",
            help="Leave unknown to use the reduced-input model." if name in ("ca", "thal") else None,
        )
    return st.number_input(
        FIELD_LABELS[name],
        min_value=0.0,
        value=None,
        key=key,
        step=0.1 if name == "oldpeak" else 1.0,
        placeholder=PLACEHOLDERS[name],
    )


def form_section(title, fields, raw, first=False):
    if not first:
        st.divider()
    st.subheader(title)
    for i in range(0, len(fields), 2):
        cols = st.columns(2, gap="medium")
        for col, name in zip(cols, fields[i : i + 2]):
            with col:
                raw[name] = input_field(name)


def empty_result():
    st.markdown(
        f"""<div class="empty-result">{heart_icon()}
        <h2>Your assessment starts here</h2>
        <p>Enter the measurements on the left to see the model’s score,
        classification, and the factors behind it.</p>
        <ol class="assessment-steps">
        <li>Fill in the clinical, blood, ECG, and exercise-test measurements.</li>
        <li>Add fluoroscopy and thallium results if available.</li>
        <li>Select <strong>Generate assessment</strong> to view your result.</li>
        </ol></div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class="result-note"><strong>Designed to be explainable.</strong>
        <p>Each assessment includes the model score and an explanation of the inputs
        that raised or lowered it.</p>
        <p>Missing specialized tests use a separately trained reduced model.</p></div>""",
        unsafe_allow_html=True,
    )


def render_result():
    result = st.session_state.get("assessment_result")
    error = st.session_state.get("assessment_error")
    if error:
        st.error(error, icon=":material/info:")
    if not result:
        empty_result()
        return
    st.markdown('<div class="eyebrow">ASSESSMENT RESULT</div>', unsafe_allow_html=True)
    st.subheader("Your result, explained.")
    st.metric("Estimated model score", f"{result['score']:.1%}")
    if result["prediction"]:
        st.warning("Possible heart disease flagged", icon=":material/info:")
        st.write(
            "The score meets or exceeds this model's decision threshold. "
            "The entered measurements suggest possible existing coronary heart disease; "
            "a clinician would need to confirm it."
        )
    else:
        st.info("Heart disease not flagged by the model", icon=":material/info:")
        st.write(
            "The score is below this model's decision threshold. "
            "This result does not rule out coronary heart disease or confirm that the patient is healthy."
        )
    st.caption(f"Decision threshold: {result['threshold']:.1%} · {result['mode'].capitalize()} input mode")
    cutoff = f"{result['threshold']:.1%}"
    st.markdown(
        "**Score range: 0%–100%**\n\n"
        "| Model flag | Score range |\n"
        "| --- | --- |\n"
        f"| Heart disease not flagged | 0% to below {cutoff} |\n"
        f"| Possible heart disease flagged | {cutoff} to 100% (cutoff included) |"
    )
    st.caption(
        "Ranges use the active model's threshold, displayed rounded. "
        "They describe the model's classification, not disease severity or a guarantee of health."
    )
    st.caption(
        "The percentage is an estimated model score for existing disease presence, "
        "not accuracy or the amount of heart damage. This model does not predict "
        "whether heart disease or a heart attack will happen in the future."
    )
    for warning in result["warnings"]:
        st.warning(warning)
    if result["selection_status"] != "feasible":
        st.warning("This configuration did not meet all development targets. See Model performance.")
    st.divider()
    st.markdown("#### What influenced this score?")
    explanation = st.session_state.get("assessment_explanation")
    if explanation:
        frame = pd.DataFrame(explanation["features"][:7])
        frame["measurement"] = frame.feature.map(FIELD_LABELS)
        frame["direction"] = frame.contribution.map(lambda v: "Raises score" if v > 0 else "Lowers score")
        chart = (
            alt.Chart(frame)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("contribution:Q", title="Contribution to model score"),
                y=alt.Y(
                    "measurement:N",
                    sort=alt.SortField(field="contribution", order="descending"),
                    title=None,
                    axis=alt.Axis(labelLimit=170),
                ),
                color=alt.Color(
                    "direction:N",
                    scale=alt.Scale(domain=["Raises score", "Lowers score"], range=["#a75635", "#08777c"]),
                    legend=alt.Legend(title=None, orient="bottom", columns=1, labelLimit=0),
                ),
                tooltip=[
                    alt.Tooltip("label:N", title="Measurement"),
                    alt.Tooltip("contribution:Q", format="+.3f", title="Contribution"),
                ],
            )
            .properties(height=245)
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#4b5e70", titleColor="#4b5e70", gridColor="#edf1f5")
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            f"Relative to a background score of {explanation['base_value']:.3f}. Model associations are not causes of disease."
        )
    else:
        st.warning("Explanation unavailable. The model score above is unchanged.")
    st.caption("Most recent submitted assessment. After editing inputs, generate again to update the result.")


def assessment(run_id, report_dir):
    page_heading(
        "Heart risk assessment",
        "Enter clinical, blood, and exercise-test measurements to classify recorded coronary disease presence.",
    )
    examples_path = report_dir / "demo_examples.json"
    examples = read_json(examples_path) if examples_path.exists() else []
    inputs, results = st.columns([1.65, 1], gap="large")
    with inputs:
        with st.form("measurements", border=False):
            raw = {}
            form_section("Clinical details", ["age", "sex", "cp", "trestbps"], raw, first=True)
            form_section("Blood & resting ECG", ["chol", "fbs", "restecg"], raw)
            form_section("Exercise testing", ["thalach", "exang", "oldpeak", "slope"], raw)
            form_section("Specialized tests · Optional", ["ca", "thal"], raw)
            st.caption(
                "Fluoroscopy and thallium are specialized tests, not echocardiography. Leave unavailable results blank."
            )
            submitted = st.form_submit_button(
                "Generate assessment", key="generate_assessment", type="primary"
            )
        if examples:
            with st.expander("Load a public dataset example", expanded=False):
                st.caption("Load a public record, or choose a particular example below.")
                demo_columns = st.columns(2)
                for column, mode in zip(demo_columns, ("full", "reduced")):
                    index = next(
                        (i + 1 for i, item in enumerate(examples) if item["description"].startswith(mode)),
                        None,
                    )
                    if index is not None:
                        column.button(
                            f"Load {mode}-mode example",
                            key=f"load_example_{mode}",
                            on_click=load_example,
                            args=(index, examples),
                            width="stretch",
                        )
                selected = st.selectbox(
                    "Optional labeled dataset example",
                    range(len(examples) + 1),
                    format_func=lambda i: "Enter measurements" if i == 0 else examples[i - 1]["description"],
                    key="example_selection",
                    on_change=choose_example,
                    args=(examples,),
                )
                if selected:
                    st.caption(
                        "Public dataset demonstration. These are historical evaluation examples, not performance estimates."
                    )
                    st.caption(examples[selected - 1]["note"])
        if submitted:
            submitted_raw = {name: st.session_state.get(f"input_{name}") for name in COLUMNS}
            st.session_state["assessment_draft"] = submitted_raw
            st.session_state.pop("assessment_result", None)
            st.session_state.pop("assessment_explanation", None)
            st.session_state.pop("assessment_error", None)
            try:
                result = predict_patient(submitted_raw, run_id)
                artifact = get_artifact(result["mode"], run_id)
            except (ValueError, FileNotFoundError, TypeError) as exc:
                message = str(exc)
                if message.startswith("Required measurements are unknown"):
                    message = "We couldn't generate an assessment. Please check the measurements and try again."
                st.session_state["assessment_error"] = message
            else:
                st.session_state["assessment_result"] = result
                with st.spinner("Explaining the model’s result…"):
                    try:
                        st.session_state["assessment_explanation"] = explain.explain_patient(
                            artifact, submitted_raw, get_explainer(result["mode"], run_id)
                        )
                    except Exception:
                        st.session_state["assessment_explanation"] = None
    with results:
        with st.container(key="assessment_output"):
            render_result()
    st.markdown(
        '<div class="assessment-footer">Educational model · Not a diagnosis. '
        "A low score does not rule out disease.</div>",
        unsafe_allow_html=True,
    )


def performance(report_dir):
    page_heading(
        "Model performance",
        "Evaluation results describe the model, not an individual assessment.",
        "EVIDENCE & LIMITATIONS",
    )
    internal = read_json(report_dir / "internal_metrics.json")
    mode = st.radio(
        "Input mode", ["full", "reduced"], format_func=str.capitalize, horizontal=True, key="performance_mode"
    )
    selected = internal[mode]["mean_repeat_metrics"]
    columns = st.columns(4)
    for col, name in zip(columns, ("accuracy", "recall", "specificity", "precision")):
        col.metric(name.capitalize(), f"{selected[name]:.1%}")
    st.caption("Recall-focused operating policy · Repeated nested cross-validation · 303 Cleveland records")
    st.markdown(
        "**Recall** measures how many disease-positive cases were detected. **Accuracy** measures all correct classifications. Neither number is a patient’s model score."
    )
    st.info(
        "Accuracy above 90% and held-out recall of 90% were not reached. Small historical cohorts limit generalization."
    )
    with st.expander("Compare operating policies and uncertainty"):
        rows = [
            {"Policy": "Recall-focused", **selected},
            {"Policy": "Default threshold 0.50", **internal[mode]["default_0_5"]},
        ]
        st.dataframe(
            pd.DataFrame(rows)
            .set_index("Policy")[["accuracy", "recall", "specificity", "precision"]]
            .style.format("{:.1%}")
        )
        st.caption(
            "Each patient is held out once in each repeat. Repeated predictions are not additional independent patients."
        )
    st.image(str(report_dir / "figures" / f"{mode}_evaluation.png"), alt=f"{mode} nested evaluation plots")
    st.subheader("Separate-center evaluation")
    external_path = report_dir / "external_metrics.json"
    if external_path.exists():
        records = []
        for cohort, result in read_json(external_path)[mode].items():
            m, e = result.get("selected", {}), result["eligibility"]
            records.append(
                {
                    "Cohort": cohort,
                    "Eligible / source": f"{e['eligible_rows']} / {e['source_rows']}",
                    **{
                        k.capitalize(): f"{m[k]:.1%}" if m.get(k) is not None else "Not estimable"
                        for k in ("accuracy", "recall", "specificity")
                    },
                }
            )
        st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")
        st.warning(
            "Reduced-mode external specificity is poor. Full-mode eligible samples are too small for meaningful validation. Complete-input exclusions can introduce selection bias."
        )


def main():
    font = base64.b64encode((UI / "assets" / "InterVariable.woff2").read_bytes()).decode("ascii")
    font_face = (
        "@font-face{font-family:'Heart Inter';font-style:normal;font-weight:100 900;"
        f"src:url(data:font/woff2;base64,{font}) format('woff2');font-display:swap;}}"
    )
    st.markdown(f"<style>{font_face}{(UI / 'theme.css').read_text()}</style>", unsafe_allow_html=True)
    st.session_state.setdefault("workspace_page", "Assessment")
    if st.session_state["workspace_page"] not in ("Assessment", "Model performance"):
        st.session_state["workspace_page"] = "Assessment"
    try:
        run_id = current_run_id()
        report_dir, _ = run_paths(run_id)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    sidebar()
    page = st.session_state["workspace_page"]
    if page == "Assessment":
        assessment(run_id, report_dir)
    elif page == "Model performance":
        performance(report_dir)


if __name__ == "__main__":
    main()
