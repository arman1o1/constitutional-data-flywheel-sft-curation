"""Streamlit interactive simulator and batch dashboard for the Constitutional Data Flywheel."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from constitutional_flywheel import (
    FALLBACK_PROBLEMS,
    ConstitutionalEvaluator,
    CurationFlywheel,
    LLMClient,
    MultiViewGenerator,
    load_dataset,
)
from constitutional_flywheel.ui_styles import DASHBOARD_CSS


def _normalize_weights(values: dict[str, float]) -> dict[str, float]:
    total = sum(values.values())
    if total <= 0:
        return values
    return {key: val / total for key, val in values.items()}


def _render_sidebar() -> dict[str, Any]:
    st.sidebar.markdown(
        "<h2 style='text-align: center; color: white; background: none; "
        "-webkit-text-fill-color: initial;'>Settings</h2>",
        unsafe_allow_html=True,
    )

    st.sidebar.subheader("LLM Configuration")
    backend = st.sidebar.selectbox(
        "LLM Backend",
        options=["mock", "openai", "ollama", "transformers"],
        index=0,
        help="Select the backend client for prompt generation and LLM-as-a-judge evaluation.",
    )

    model_name = "mock-model"
    api_key = ""
    ollama_url = "http://localhost:11434/api/chat"

    if backend == "openai":
        model_name = st.sidebar.text_input("OpenAI Model", value="gpt-6.2-sol")
        api_key = st.sidebar.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    elif backend == "ollama":
        model_name = st.sidebar.text_input("Ollama Model", value="qwen4:35b-a3b")
        ollama_url = st.sidebar.text_input("Ollama URL", value="http://localhost:11434/api/chat")
    elif backend == "transformers":
        model_name = st.sidebar.text_input(
            "Hugging Face Model Path", value="Qwen/Qwen2.5-Math-1.5B-Instruct"
        )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Curation Controls")
    top_n_percent = st.sidebar.slider(
        "Top-N% Curation Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.8,
        step=0.05,
        help="Keep only the top-N% of accurate solutions ranked by composite score.",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Constitutional Weights")

    with st.sidebar.expander("CoT Template Weights"):
        cot_weights = _normalize_weights(
            {
                "accuracy": st.slider("Accuracy (CoT)", 0.0, 1.0, 0.6, 0.05),
                "completeness": st.slider("Completeness (CoT)", 0.0, 1.0, 0.4, 0.05),
            }
        )

    with st.sidebar.expander("Verification Template Weights"):
        ver_weights = _normalize_weights(
            {
                "accuracy": st.slider("Accuracy (Ver)", 0.0, 1.0, 0.5, 0.05),
                "completeness": st.slider("Completeness (Ver)", 0.0, 1.0, 0.3, 0.05),
                "verification": st.slider("Verification (Ver)", 0.0, 1.0, 0.2, 0.05),
            }
        )

    with st.sidebar.expander("Alternative Template Weights"):
        alt_weights = _normalize_weights(
            {
                "accuracy": st.slider("Accuracy (Alt)", 0.0, 1.0, 0.5, 0.05),
                "completeness": st.slider("Completeness (Alt)", 0.0, 1.0, 0.3, 0.05),
                "novelty": st.slider("Novelty (Alt)", 0.0, 1.0, 0.2, 0.05),
            }
        )

    return {
        "backend": backend,
        "model_name": model_name,
        "api_key": api_key,
        "ollama_url": ollama_url,
        "top_n_percent": top_n_percent,
        "weights": {
            "cot": cot_weights,
            "verification": ver_weights,
            "alternative": alt_weights,
        },
    }


def _render_header() -> None:
    st.markdown("<h1 class='main-title'>Constitutional Data Flywheel</h1>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>Curation dashboard for generating, evaluating, and filtering "
        "high-quality SFT math reasoning data.</div>",
        unsafe_allow_html=True,
    )

    cols = st.columns(4)
    principles = [
        ("Accuracy", "#6C5CE7", "Arrives at the exact numerical answer.", "Binary Check"),
        (
            "Completeness",
            "#00CEC9",
            "Shows step-by-step reasoning and intermediate calculations.",
            "Heuristic",
        ),
        (
            "Verification",
            "#FD79A8",
            "Validates the result via sanity checks or inverse reasoning.",
            "Heuristic / LLM",
        ),
        (
            "Novelty",
            "#FFB8B8",
            "Alternative solution uses a genuinely different approach.",
            "Heuristic / LLM",
        ),
    ]
    for col, (name, color, desc, method) in zip(cols, principles, strict=True):
        with col:
            st.markdown(
                f"""
                <div class="glass-card" style="padding: 16px; min-height: 150px; border-top: 3px solid {color}; margin-bottom: 0;">
                    <div style="font-weight: 700; font-size: 1.1rem; color: white; display: flex; justify-content: space-between;">
                        <span>{name}</span>
                        <span style="font-size: 0.75rem; background: rgba(255,255,255,0.08); padding: 2px 6px; border-radius: 4px; color: {color}">{method}</span>
                    </div>
                    <div style="font-size: 0.82rem; color: #94A3B8; margin-top: 10px; line-height: 1.4;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='margin-bottom: 24px;'></div>", unsafe_allow_html=True)


def _render_simulator_tab(cfg: dict[str, Any]) -> None:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown(
        "<div class='glass-card-header'>Single Problem Sandbox</div>", unsafe_allow_html=True
    )

    sim_col1, sim_col2 = st.columns([2, 1])
    sample_options = [item["question"] for item in FALLBACK_PROBLEMS[:3]] + ["Custom Problem..."]

    with sim_col1:
        sample_sel = st.selectbox("Choose a sample problem or input your own", sample_options)
        if sample_sel == "Custom Problem...":
            default_prob = FALLBACK_PROBLEMS[4]["question"]
            default_gt = float(FALLBACK_PROBLEMS[4]["ground_truth_answer"])
        else:
            matched = next(item for item in FALLBACK_PROBLEMS if item["question"] == sample_sel)
            default_prob = matched["question"]
            default_gt = float(matched["ground_truth_answer"])

        prob_input = st.text_area("Problem Statement", value=default_prob, height=160)

    with sim_col2:
        gt_input = st.number_input("Expected Ground Truth Answer", value=default_gt, step=1.0)
        st.markdown("<br>", unsafe_allow_html=True)
        run_sim = st.button("Generate & Evaluate Multi-Views")

    st.markdown("</div>", unsafe_allow_html=True)

    if not run_sim:
        return

    if cfg["backend"] == "openai" and not cfg["api_key"]:
        st.error("Please provide your OpenAI API key in the sidebar.")
        return

    with st.spinner("Generating and evaluating views..."):
        client = LLMClient(
            backend=cfg["backend"],
            model_name=cfg["model_name"],
            api_key=cfg["api_key"] or None,
            ollama_url=cfg["ollama_url"],
        )
        generator = MultiViewGenerator(client)
        solutions = generator.generate_views(prob_input)
        evaluator = ConstitutionalEvaluator(client)
        eval_res = evaluator.evaluate_problem(
            prob_input, gt_input, solutions, weights=cfg["weights"]
        )

    st.markdown("### Evaluation Results")
    m_cols = st.columns(3)
    badge_map = {
        "cot": (
            "<span class='badge badge-cot'>Standard CoT</span>",
            "border-top: 4px solid #6C5CE7;",
        ),
        "verification": (
            "<span class='badge badge-verification'>Verification-Enforced</span>",
            "border-top: 4px solid #00CEC9;",
        ),
        "alternative": (
            "<span class='badge badge-alternative'>Alternative Method</span>",
            "border-top: 4px solid #FD79A8;",
        ),
    }

    for col, sol in zip(m_cols, eval_res["solutions"], strict=False):
        template = sol["template"]
        scores = sol["scores"]
        badge_html, card_border = badge_map.get(template, badge_map["alternative"])

        with col:
            extra_rows = ""
            if "verification" in scores:
                extra_rows += (
                    "<div style='display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;'>"
                    "<span style='color:#94A3B8;'>Verification:</span>"
                    f"<span style='color:white; font-weight:600;'>{scores['verification']:.3f}</span></div>"
                )
            if "novelty" in scores:
                extra_rows += (
                    "<div style='display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;'>"
                    "<span style='color:#94A3B8;'>Novelty:</span>"
                    f"<span style='color:white; font-weight:600;'>{scores['novelty']:.3f}</span></div>"
                )

            acc_color = "#00CEC9" if scores.get("accuracy", 0) == 1 else "#EF4444"
            st.markdown(
                f"""
                <div class="glass-card" style="{card_border} padding: 18px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                        {badge_html}
                        <span style="font-weight:700; color:white; font-size:1.1rem;">Rank #{sol["rank"]}</span>
                    </div>
                    <div style="font-size:0.8rem; color:#94A3B8; margin-bottom:4px;">COMPOSITE SCORE</div>
                    <div style="font-family:'Outfit'; font-size:2rem; font-weight:800; color:white; margin-bottom:15px;">{sol["composite_score"]:.3f}</div>
                    <div style="border-top: 1px solid rgba(255,255,255,0.05); padding-top:10px;">
                        <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                            <span style="color:#94A3B8;">Accuracy:</span>
                            <span style="color:{acc_color}; font-weight:600;">{scores.get("accuracy", 0)}</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                            <span style="color:#94A3B8;">Completeness:</span>
                            <span style="color:white; font-weight:600;">{scores.get("completeness", 0):.3f}</span>
                        </div>
                        {extra_rows}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            score_df = pd.DataFrame(
                [{"Metric": k.capitalize(), "Score": v} for k, v in scores.items()]
            )
            fig = px.bar(
                score_df,
                x="Score",
                y="Metric",
                orientation="h",
                range_x=[0, 1],
                color="Metric",
                color_discrete_map={
                    "Accuracy": "#10B981" if scores.get("accuracy", 0) == 1 else "#EF4444",
                    "Completeness": "#3B82F6",
                    "Verification": "#00CEC9",
                    "Novelty": "#FD79A8",
                },
                template="plotly_dark",
                height=140,
            )
            fig.update_layout(
                margin={"l": 10, "r": 10, "t": 10, "b": 10},
                showlegend=False,
                xaxis_title=None,
                yaxis_title=None,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True, key=f"fig_{template}")
            st.markdown("**Generated Response:**")
            st.code(sol["response"], language="markdown")


def _render_batch_tab(cfg: dict[str, Any]) -> None:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown(
        "<div class='glass-card-header'>Run Data Curation Pipeline</div>", unsafe_allow_html=True
    )

    batch_col1, batch_col2 = st.columns([2, 1])
    with batch_col1:
        dataset_source = st.radio(
            "Dataset Source",
            options=["Fallback Examples (Default)", "Custom JSONL Upload"],
            horizontal=True,
        )
        if dataset_source == "Custom JSONL Upload":
            uploaded_file = st.file_uploader("Upload JSONL problems file", type=["jsonl"])
            if uploaded_file is not None:
                temp_path = Path("output/temp_problems.jsonl")
                temp_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path.write_bytes(uploaded_file.getbuffer())
                st.session_state.dataset_path = str(temp_path)
                st.success("File uploaded successfully!")
        else:
            st.session_state.dataset_path = ""

    with batch_col2:
        max_problems = st.number_input(
            "Process Limit (Subset size)",
            min_value=1,
            max_value=10000,
            value=5,
            help="Limit the pipeline run to control runtime and API usage.",
        )
        st.markdown("<br>", unsafe_allow_html=True)
        run_pipeline_btn = st.button("Run Curation Flywheel")

    st.markdown("</div>", unsafe_allow_html=True)

    try:
        raw_problems = load_dataset(
            st.session_state.dataset_path or None,
            allow_hf_fallback=False,
        )
    except Exception as exc:
        st.error(f"Error loading dataset: {exc}")
        raw_problems = []

    if raw_problems:
        st.markdown(
            f"**Loaded Dataset Preview** ({min(len(raw_problems), max_problems)} of "
            f"{len(raw_problems)} problems selected):"
        )
        df_preview = pd.DataFrame(raw_problems[:max_problems])
        display_cols = [
            col
            for col in ("question", "problem", "ground_truth_answer", "answer")
            if col in df_preview.columns
        ]
        if display_cols:
            st.dataframe(df_preview[display_cols].head(), use_container_width=True)

    if not run_pipeline_btn:
        return

    if cfg["backend"] == "openai" and not cfg["api_key"]:
        st.error("Please provide your OpenAI API key in the sidebar.")
        return

    client = LLMClient(
        backend=cfg["backend"],
        model_name=cfg["model_name"],
        api_key=cfg["api_key"] or None,
        ollama_url=cfg["ollama_url"],
    )
    generator = MultiViewGenerator(client)
    evaluator = ConstitutionalEvaluator(client)
    flywheel = CurationFlywheel(generator, evaluator, output_dir="output")

    subset_problems = raw_problems[:max_problems]
    progress_bar = st.progress(0)
    status_text = st.empty()
    start_time = time.time()

    def _on_progress(current: int, total: int, question: str) -> None:
        status_text.text(f"Processing question {current}/{total}: {question[:80]}...")
        if total > 0:
            progress_bar.progress(current / total)

    flywheel.run_pipeline(
        subset_problems,
        top_n_percent=cfg["top_n_percent"],
        weights=cfg["weights"],
        save_intermediates=True,
        progress_callback=_on_progress,
    )

    elapsed = time.time() - start_time
    status_text.text(f"Pipeline completed in {elapsed:.1f}s!")
    st.session_state.pipeline_results = flywheel.last_run_details
    curated_count = flywheel.last_run_details["curated_problems"]
    st.success(
        f"Flywheel curation complete! {curated_count} high-quality examples selected out of "
        f"{len(subset_problems)} inputs."
    )


def _render_analytics_tab() -> None:
    results = st.session_state.pipeline_results
    if results is None:
        st.info(
            "Run the Batch Curation Pipeline in Tab 2 to generate analytics and export SFT data."
        )
        return

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown(
        "<div class='glass-card-header'>Curation Pipeline KPI Metrics</div>", unsafe_allow_html=True
    )

    curation_rate = (
        (results["curated_problems"] / results["total_problems"]) * 100
        if results["total_problems"] > 0
        else 0.0
    )
    kpis = [
        (str(results["total_problems"]), "Input Problems", "#FFFFFF"),
        (str(results["correct_problems"]), "Correct Solutions Found", "#6C5CE7"),
        (str(results["curated_problems"]), "Final Curated SFT Count", "#00CEC9"),
        (f"{curation_rate:.1f}%", "Yield Rate", "#FD79A8"),
    ]
    for col, (val, label, color) in zip(st.columns(4), kpis, strict=True):
        with col:
            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-val" style="color: {color};">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2)
    curated_items = results["best_correct"][: results["curated_problems"]]

    with chart_col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(
            "<div class='glass-card-header'>Selected Template Distribution</div>",
            unsafe_allow_html=True,
        )
        templates = [sol["template"] for sol in curated_items]
        if templates:
            template_counts = pd.Series(templates).value_counts().reset_index()
            template_counts.columns = ["Template", "Count"]
            fig_pie = px.pie(
                template_counts,
                values="Count",
                names="Template",
                color="Template",
                color_discrete_map={
                    "cot": "#6C5CE7",
                    "verification": "#00CEC9",
                    "alternative": "#FD79A8",
                },
                hole=0.4,
                template="plotly_dark",
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin={"l": 20, "r": 20, "t": 20, "b": 20},
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No curated solutions found to display template distribution.")
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_col2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(
            "<div class='glass-card-header'>Score Distributions</div>", unsafe_allow_html=True
        )
        df_scores = pd.DataFrame(
            [
                {
                    "Problem": sol["problem"][:30],
                    "Composite": sol["composite_score"],
                    "Completeness": sol["scores"].get("completeness", 0),
                }
                for sol in curated_items
            ]
        )
        if not df_scores.empty:
            fig_box = px.box(
                df_scores,
                y=["Composite", "Completeness"],
                template="plotly_dark",
                color_discrete_sequence=["#6C5CE7", "#00CEC9"],
            )
            fig_box.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin={"l": 20, "r": 20, "t": 20, "b": 20},
                yaxis_title="Score",
            )
            st.plotly_chart(fig_box, use_container_width=True)
        else:
            st.info("No scores data to display.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown(
        "<div class='glass-card-header'>Browse & Download SFT Data</div>", unsafe_allow_html=True
    )

    def _read_optional(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.exists() else ""

    d_cols = st.columns(3)
    with d_cols[0]:
        st.download_button(
            label="Download Curated SFT Dataset (.jsonl)",
            data=_read_optional(Path("output/curated_sft.jsonl")),
            file_name="curated_sft_dataset.jsonl",
            mime="application/x-jsonlines",
            use_container_width=True,
        )
    with d_cols[1]:
        st.download_button(
            label="Download Evaluation Logs (.json)",
            data=_read_optional(Path("output/evaluation_results.json")),
            file_name="evaluation_results.json",
            mime="application/json",
            use_container_width=True,
        )
    with d_cols[2]:
        st.download_button(
            label="Download Raw Generations (.json)",
            data=_read_optional(Path("output/generated_solutions.json")),
            file_name="generated_solutions.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("<br>**Curated SFT Examples Preview (JSON):**", unsafe_allow_html=True)
    st.json(results["sft_dataset"][:5])
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Constitutional Data Flywheel",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)

    st.session_state.setdefault("pipeline_results", None)
    st.session_state.setdefault("dataset_path", "")

    cfg = _render_sidebar()
    _render_header()

    tab1, tab2, tab3 = st.tabs(
        ["Interactive Simulator", "Batch Flywheel Runner", "Curation Analytics & Export"]
    )
    with tab1:
        _render_simulator_tab(cfg)
    with tab2:
        _render_batch_tab(cfg)
    with tab3:
        _render_analytics_tab()


if __name__ == "__main__":
    main()
