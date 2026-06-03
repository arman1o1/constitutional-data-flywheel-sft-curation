import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import time
from typing import List, Dict, Any, Optional

from src.generator import LLMClient, MultiViewGenerator
from src.evaluator import ConstitutionalEvaluator
from src.flywheel import CurationFlywheel
from src.utils import load_dataset, save_json

# ==============================================================================
# PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Constitutional Data Flywheel",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Premium Dark Glassmorphism Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');
    
    /* Main Layout Styling */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #0A0A16;
        color: #E2E8F0;
    }
    
    /* Custom Headers with Gradients */
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
    }
    
    .main-title {
        font-size: 3rem !important;
        background: linear-gradient(135deg, #6C5CE7 0%, #00CEC9 50%, #FD79A8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
        text-shadow: 0 0 20px rgba(108, 92, 231, 0.2);
    }
    
    .subtitle {
        font-size: 1.15rem;
        color: #94A3B8;
        margin-bottom: 30px;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0E0E22 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Card Styles */
    .glass-card {
        background: rgba(255, 255, 255, 0.02);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.06);
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
        margin-bottom: 24px;
    }
    
    .glass-card-header {
        font-family: 'Outfit', sans-serif;
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 15px;
        color: #FFFFFF;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        padding-bottom: 8px;
    }
    
    /* Metric Cards */
    .metric-container {
        display: flex;
        justify-content: space-between;
        gap: 16px;
        margin-bottom: 24px;
    }
    
    .metric-box {
        flex: 1;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        transition: transform 0.2s ease, border 0.2s ease;
    }
    
    .metric-box:hover {
        transform: translateY(-2px);
        border: 1px solid rgba(108, 92, 231, 0.2);
    }
    
    .metric-val {
        font-family: 'Outfit', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 4px;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #94A3B8;
        font-weight: 500;
    }
    
    /* Badges */
    .badge {
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.75rem;
        display: inline-block;
        margin-bottom: 8px;
    }
    .badge-cot {
        background-color: rgba(108, 92, 231, 0.15);
        color: #A8A5FF;
        border: 1px solid rgba(108, 92, 231, 0.3);
    }
    .badge-verification {
        background-color: rgba(0, 206, 201, 0.15);
        color: #00CEC9;
        border: 1px solid rgba(0, 206, 201, 0.3);
    }
    .badge-alternative {
        background-color: rgba(253, 121, 168, 0.15);
        color: #FD79A8;
        border: 1px solid rgba(253, 121, 168, 0.3);
    }
    
    /* Styling Streamlit Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #6C5CE7 0%, #4B3BC4 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(108, 92, 231, 0.3) !important;
    }
    .stButton>button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(108, 92, 231, 0.4) !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
st.sidebar.markdown("<h2 style='text-align: center; color: white; background: none; -webkit-text-fill-color: initial;'>⚙️ Settings</h2>", unsafe_allow_html=True)

# Section 1: LLM Engine Settings
st.sidebar.subheader("LLM Configuration")
backend = st.sidebar.selectbox(
    "LLM Backend",
    options=["mock", "openai", "ollama", "transformers"],
    index=0,
    help="Select the backend client to use for prompt generation & LLM-as-a-judge evers."
)

model_name = "mock-model"
api_key = ""
ollama_url = "http://localhost:11434/api/chat"

if backend == "openai":
    model_name = st.sidebar.text_input("OpenAI Model", value="gpt-4o-mini")
    api_key = st.sidebar.text_input("OpenAI API Key", type="password", placeholder="sk-...")
elif backend == "ollama":
    model_name = st.sidebar.text_input("Ollama Model", value="llama3.2:3b")
    ollama_url = st.sidebar.text_input("Ollama URL", value="http://localhost:11434/api/chat")
elif backend == "transformers":
    model_name = st.sidebar.text_input("Hugging Face Model Path", value="Qwen/Qwen2.5-Math-1.5B-Instruct")

# Section 2: Curation Controls
st.sidebar.markdown("---")
st.sidebar.subheader("Curation Controls")
top_n_percent = st.sidebar.slider(
    "Top-N% Curation Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.8,
    step=0.05,
    help="Keep only the top-N% of accurate solutions ranked by composite score."
)

# Section 3: Customizable Scoring Weights
st.sidebar.markdown("---")
st.sidebar.subheader("Constitutional Weights")

with st.sidebar.expander("CoT Template Weights"):
    w_cot_acc = st.slider("Accuracy (CoT)", 0.0, 1.0, 0.6, 0.05)
    w_cot_comp = st.slider("Completeness (CoT)", 0.0, 1.0, 0.4, 0.05)
    # Normalize CoT
    total_cot = w_cot_acc + w_cot_comp
    if total_cot > 0:
        w_cot_acc /= total_cot
        w_cot_comp /= total_cot

with st.sidebar.expander("Verification Template Weights"):
    w_ver_acc = st.slider("Accuracy (Ver)", 0.0, 1.0, 0.5, 0.05)
    w_ver_comp = st.slider("Completeness (Ver)", 0.0, 1.0, 0.3, 0.05)
    w_ver_v = st.slider("Verification (Ver)", 0.0, 1.0, 0.2, 0.05)
    # Normalize Verification
    total_ver = w_ver_acc + w_ver_comp + w_ver_v
    if total_ver > 0:
        w_ver_acc /= total_ver
        w_ver_comp /= total_ver
        w_ver_v /= total_ver

with st.sidebar.expander("Alternative Template Weights"):
    w_alt_acc = st.slider("Accuracy (Alt)", 0.0, 1.0, 0.5, 0.05)
    w_alt_comp = st.slider("Completeness (Alt)", 0.0, 1.0, 0.3, 0.05)
    w_alt_nov = st.slider("Novelty (Alt)", 0.0, 1.0, 0.2, 0.05)
    # Normalize Alternative
    total_alt = w_alt_acc + w_alt_comp + w_alt_nov
    if total_alt > 0:
        w_alt_acc /= total_alt
        w_alt_comp /= total_alt
        w_alt_nov /= total_alt

weights = {
    "cot": {"accuracy": w_cot_acc, "completeness": w_cot_comp},
    "verification": {"accuracy": w_ver_acc, "completeness": w_ver_comp, "verification": w_ver_v},
    "alternative": {"accuracy": w_alt_acc, "completeness": w_alt_comp, "novelty": w_alt_nov}
}

# ==============================================================================
# MAIN PAGE RENDER
# ==============================================================================
st.markdown("<h1 class='main-title'>🎯 Constitutional Data Flywheel</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Curation dashboard for generating, evaluating, and filtering high-quality SFT math reasoning data.</div>", unsafe_allow_html=True)

# Constitutional Principles Cards
cols = st.columns(4)
principles = [
    ("Accuracy", "#6C5CE7", "The solution must arrive at the correct numerical answer.", "Binary Check"),
    ("Completeness", "#00CEC9", "Shows step-by-step reasoning & intermediate formulas.", "Heuristic Check"),
    ("Verification", "#FD79A8", "Validates answer internally (e.g. sanity checks, constraints).", "Heuristic / LLM"),
    ("Novelty", "#FFB8B8", "Alternative answers must use a genuinely different method.", "Heuristic / LLM")
]
for i, (name, color, desc, method) in enumerate(principles):
    with cols[i]:
        st.markdown(f"""
        <div class="glass-card" style="padding: 16px; min-height: 160px; border-top: 3px solid {color}; margin-bottom: 0;">
            <div style="font-weight: 700; font-size: 1.1rem; color: white; display: flex; justify-content: space-between;">
                <span>{name}</span>
                <span style="font-size: 0.75rem; background: rgba(255,255,255,0.08); padding: 2px 6px; border-radius: 4px; color: {color}">{method}</span>
            </div>
            <div style="font-size: 0.82rem; color: #94A3B8; margin-top: 10px; line-height: 1.4;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<div style='margin-bottom: 30px;'></div>", unsafe_allow_html=True)

# Initialize Session State
if 'pipeline_results' not in st.session_state:
    st.session_state.pipeline_results = None
if 'loaded_problems' not in st.session_state:
    st.session_state.loaded_problems = None
if 'dataset_path' not in st.session_state:
    st.session_state.dataset_path = ""

# Main App Tabs
tab1, tab2, tab3 = st.tabs(["🚀 Interactive Simulator", "⚙️ Batch Flywheel Runner", "📊 Curation Analytics & Export"])

# ==============================================================================
# TAB 1: INTERACTIVE SIMULATOR (SINGLE PROBLEM)
# ==============================================================================
with tab1:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='glass-card-header'>Single Problem Sandbox</div>", unsafe_allow_html=True)
    
    sim_col1, sim_col2 = st.columns([2, 1])
    
    with sim_col1:
        # Prepopulate select box with fallback questions
        sample_problems = [
            "Maddox and Theo both bought 3 Polaroid Cameras, each sold at $20 per camera from Amazon, and decided to sell them on eBay. Maddox sold his cameras at $28 each, while Theo sold his cameras at $23 each. How much more profit did Maddox get from the sale of his cameras than Theo?",
            "A baker is making bread according to a recipe that requires him to use 3 eggs for every 2 cups of flour. If the baker wants to use up the 6 cups of flour he has remaining in his pantry, how many eggs will he need to use?",
            "Sam bought 4 books for $15 each and 2 notebooks for $5 each. If he gave the cashier a $100 bill, how much change should he receive?",
            "Custom Problem..."
        ]
        
        sample_sel = st.selectbox("Choose a sample problem or input your own", sample_problems)
        
        if sample_sel == "Custom Problem...":
            default_prob = "A garden has 20 rows of flowers, with 15 flowers in each row. If 30% of the flowers are roses and the rest are tulips, how many tulips are in the garden?"
            default_gt = 210.0
        elif "maddox" in sample_sel.lower():
            default_prob = sample_sel
            default_gt = 15.0
        elif "baker" in sample_sel.lower():
            default_prob = sample_sel
            default_gt = 9.0
        else:
            default_prob = sample_sel
            default_gt = 30.0
            
        prob_input = st.text_area("Problem Statement", value=default_prob, height=180)
        
    with sim_col2:
        gt_input = st.number_input("Expected Ground Truth Answer", value=default_gt, step=1.0)
        st.markdown("<br>", unsafe_allow_html=True)
        run_sim = st.button("Generate & Evaluate Multi-Views")
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    if run_sim:
        with st.spinner("Generating and evaluating views..."):
            # Set up LLM Client
            if backend == "openai" and not api_key:
                st.error("Error: Please provide your OpenAI API key in the settings panel.")
            else:
                os.environ["OPENAI_API_KEY"] = api_key
                os.environ["OLLAMA_URL"] = ollama_url
                
                client = LLMClient(backend=backend, model_name=model_name)
                
                # Check for mock custom solver interception
                is_custom_mock = (backend == "mock" and not any(k in prob_input.lower() for k in ["maddox", "baker", "sam"]))
                
                if is_custom_mock:
                    # Dynamically inject the custom solution
                    solutions = {
                        "cot": {
                            "prompt": "Mock CoT",
                            "response": f"Let's solve the math problem: {prob_input}\nStep 1: Identify the variables. We need the final count.\nStep 2: Let's run calculations based on parameters.\nStep 3: Calculating answer: we get {gt_input}.\n#### {gt_input}"
                        },
                        "verification": {
                            "prompt": "Mock Verification",
                            "response": f"Let's solve the math problem: {prob_input}\nStep 1: Analyze constraints.\nStep 2: Solving shows value {gt_input}.\nVerification Step:\nLet's verify by double-checking the calculation: the logic holds and the answer is indeed {gt_input}.\n#### {gt_input}"
                        },
                        "alternative": {
                            "prompt": "Mock Alternative",
                            "response": f"Alternative Approach:\nWe can solve this problem in another way. Let's represent this visually or via units.\nThis yields {gt_input}.\n#### {gt_input}"
                        }
                    }
                else:
                    generator = MultiViewGenerator(client)
                    solutions = generator.generate_views(prob_input)
                
                # Evaluate solutions using the weights
                evaluator = ConstitutionalEvaluator(client)
                eval_res = evaluator.evaluate_problem(prob_input, gt_input, solutions, weights=weights)
                
                # Display Results
                st.markdown("### Evaluation Results")
                
                # Metric display
                m_cols = st.columns(3)
                for idx, sol in enumerate(eval_res["solutions"]):
                    template = sol["template"]
                    comp_score = sol["composite_score"]
                    scores = sol["scores"]
                    response = sol["response"]
                    
                    with m_cols[idx]:
                        # Assign template badges
                        if template == "cot":
                            badge_html = "<span class='badge badge-cot'>Standard CoT</span>"
                            card_border = "border-top: 4px solid #6C5CE7;"
                        elif template == "verification":
                            badge_html = "<span class='badge badge-verification'>Verification-Enforced</span>"
                            card_border = "border-top: 4px solid #00CEC9;"
                        else:
                            badge_html = "<span class='badge badge-alternative'>Alternative Method</span>"
                            card_border = "border-top: 4px solid #FD79A8;"
                            
                        # HTML score representation
                        st.markdown(f"""
                        <div class="glass-card" style="{card_border} padding: 18px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                                {badge_html}
                                <span style="font-weight:700; color:white; font-size:1.1rem;">Rank #{sol['rank']}</span>
                            </div>
                            <div style="font-size:0.8rem; color:#94A3B8; margin-bottom:4px;">COMPOSITE SCORE</div>
                            <div style="font-family:'Outfit'; font-size:2rem; font-weight:800; color:white; margin-bottom:15px;">{comp_score:.3f}</div>
                            <div style="border-top: 1px solid rgba(255,255,255,0.05); padding-top:10px;">
                                <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                                    <span style="color:#94A3B8;">Accuracy:</span>
                                    <span style="color:{'#00CEC9' if scores.get('accuracy', 0)==1 else '#EF4444'}; font-weight:600;">{scores.get('accuracy', 0)}</span>
                                </div>
                                <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                                    <span style="color:#94A3B8;">Completeness:</span>
                                    <span style="color:white; font-weight:600;">{scores.get('completeness', 0):.3f}</span>
                                </div>
                                {f'''
                                <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                                    <span style="color:#94A3B8;">Verification:</span>
                                    <span style="color:white; font-weight:600;">{scores.get('verification', 0):.3f}</span>
                                </div>
                                ''' if 'verification' in scores else ''}
                                {f'''
                                <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                                    <span style="color:#94A3B8;">Novelty:</span>
                                    <span style="color:white; font-weight:600;">{scores.get('novelty', 0):.3f}</span>
                                </div>
                                ''' if 'novelty' in scores else ''}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Plotly Horizontal Bar Chart of Scores
                        score_df = pd.DataFrame([
                            {"Metric": k.capitalize(), "Score": v} for k, v in scores.items()
                        ])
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
                                "Novelty": "#FD79A8"
                            },
                            template="plotly_dark",
                            height=140
                        )
                        fig.update_layout(
                            margin=dict(l=10, r=10, t=10, b=10),
                            showlegend=False,
                            xaxis_title=None,
                            yaxis_title=None,
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )
                        st.plotly_chart(fig, use_container_width=True, key=f"fig_{template}")
                        
                        # Solution view
                        st.markdown("**Generated Response:**")
                        st.code(response, language="markdown")

# ==============================================================================
# TAB 2: BATCH FLYWHEEL RUNNER
# ==============================================================================
with tab2:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='glass-card-header'>Run Data Curation Pipeline</div>", unsafe_allow_html=True)
    
    batch_col1, batch_col2 = st.columns([2, 1])
    
    with batch_col1:
        dataset_source = st.radio(
            "Dataset Source",
            options=["Fallback Examples (Default)", "Custom JSONL Upload"],
            horizontal=True
        )
        
        if dataset_source == "Custom JSONL Upload":
            uploaded_file = st.file_uploader("Upload JSONL problems file", type=["jsonl"])
            if uploaded_file is not None:
                # Save uploaded file temporarily
                temp_path = "output/temp_problems.jsonl"
                os.makedirs("output", exist_ok=True)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.session_state.dataset_path = temp_path
                st.success("File uploaded successfully!")
        else:
            st.session_state.dataset_path = ""
            
    with batch_col2:
        max_problems = st.number_input(
            "Process Limit (Subset size)",
            min_value=1,
            max_value=10000,
            value=5,
            help="Limit the pipeline run to a small subset for demonstration / API budget control."
        )
        st.markdown("<br>", unsafe_allow_html=True)
        run_pipeline_btn = st.button("Run Curation Flywheel")
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Load dataset display
    try:
        raw_problems = load_dataset(st.session_state.dataset_path)
        st.session_state.loaded_problems = raw_problems
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        raw_problems = []
        
    if raw_problems:
        st.markdown(f"**Loaded Dataset Preview** ({min(len(raw_problems), max_problems)} of {len(raw_problems)} problems selected for pipeline):")
        df_preview = pd.DataFrame(raw_problems[:max_problems])
        # format display
        if "question" in df_preview.columns:
            display_cols = ["question", "ground_truth_answer"] if "ground_truth_answer" in df_preview.columns else ["question", "answer"]
            st.dataframe(df_preview[display_cols].head(), use_container_width=True)
            
    if run_pipeline_btn:
        if backend == "openai" and not api_key:
            st.error("Error: Please provide your OpenAI API key in the settings panel.")
        else:
            os.environ["OPENAI_API_KEY"] = api_key
            os.environ["OLLAMA_URL"] = ollama_url
            
            # Setup flywheel classes
            client = LLMClient(backend=backend, model_name=model_name)
            generator = MultiViewGenerator(client)
            evaluator = ConstitutionalEvaluator(client)
            flywheel = CurationFlywheel(generator, evaluator, output_dir="output")
            
            subset_problems = raw_problems[:max_problems]
            
            # Run simulation with standard Streamlit progress bars
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            curated_sft = []
            raw_gens = []
            evaluations = []
            
            status_text.text("Starting pipeline...")
            start_time = time.time()
            
            for idx, item in enumerate(subset_problems):
                question = item.get("question") or item.get("problem")
                gt_answer = item.get("ground_truth_answer") or item.get("answer")
                
                try:
                    gt_val = float(str(gt_answer).split("####")[-1].replace(",", "").strip())
                except (ValueError, TypeError, AttributeError):
                    gt_val = 0.0
                
                status_text.text(f"Processing question {idx+1}/{len(subset_problems)}: {question[:80]}...")
                
                # Check for custom mock sandbox mock data
                is_custom_mock = (backend == "mock" and not any(k in question.lower() for k in ["maddox", "baker", "sam"]))
                if is_custom_mock:
                    solutions = {
                        "cot": {"prompt": "Mock CoT", "response": f"Step-by-step math proof: {question}\nWe calculate value: {gt_val}.\n#### {gt_val}"},
                        "verification": {"prompt": "Mock Ver", "response": f"Math reasoning: {question}\nValue calculations match: {gt_val}.\nVerification: inverse calculations match {gt_val}.\n#### {gt_val}"},
                        "alternative": {"prompt": "Mock Alt", "response": f"Alternative view: {question}\nAlternative math path leads to: {gt_val}.\n#### {gt_val}"}
                    }
                else:
                    solutions = generator.generate_views(question)
                
                raw_gens.append({
                    "index": idx,
                    "problem": question,
                    "ground_truth": gt_val,
                    "solutions": solutions
                })
                
                eval_res = evaluator.evaluate_problem(question, gt_val, solutions, weights=weights)
                evaluations.append(eval_res)
                
                progress_bar.progress((idx + 1) / len(subset_problems))
                
            status_text.text("Applying correctness filtering & ranking...")
            
            # Post-filtering & sorting
            best_correct = []
            for eval_item in evaluations:
                prob = eval_item["problem"]
                gt = eval_item["ground_truth"]
                sols = eval_item["solutions"]
                
                # Filter accurate solutions
                corrects = [s for s in sols if s["scores"].get("accuracy", 0.0) >= 1.0]
                if corrects:
                    best_sol = corrects[0] # first element is highest composite
                    best_correct.append({
                        "problem": prob,
                        "ground_truth": gt,
                        "template": best_sol["template"],
                        "response": best_sol["response"],
                        "scores": best_sol["scores"],
                        "composite_score": best_sol["composite_score"]
                    })
            
            # Top-N% Threshold
            best_correct.sort(key=lambda x: x["composite_score"], reverse=True)
            num_to_keep = int(len(best_correct) * top_n_percent)
            if best_correct and num_to_keep == 0:
                num_to_keep = 1
                
            curated_solutions = best_correct[:num_to_keep]
            
            # Format to SFT
            sft_dataset = []
            for sol in curated_solutions:
                sft_dataset.append({
                    "messages": [
                        {"role": "user", "content": sol["problem"]},
                        {"role": "assistant", "content": sol["response"]}
                    ],
                    "metadata": {
                        "template_source": sol["template"],
                        "scores": sol["scores"],
                        "composite_score": sol["composite_score"],
                        "ground_truth": sol["ground_truth"]
                    }
                })
                
            # Save files
            save_json(raw_gens, "output/generated_solutions.json")
            save_json(evaluations, "output/evaluation_results.json")
            with open("output/curated_sft.jsonl", "w", encoding="utf-8") as f:
                for item in sft_dataset:
                    f.write(json.dumps(item) + "\n")
                    
            elapsed = time.time() - start_time
            status_text.text(f"Pipeline completed in {elapsed:.1f}s!")
            
            # Store to session state
            st.session_state.pipeline_results = {
                "total_problems": len(subset_problems),
                "correct_problems": len(best_correct),
                "curated_problems": len(curated_solutions),
                "sft_dataset": sft_dataset,
                "evaluations": evaluations,
                "best_correct": best_correct
            }
            
            st.success(f"Flywheel curation complete! {len(curated_solutions)} high-quality examples selected out of {len(subset_problems)} inputs.")

# ==============================================================================
# TAB 3: CURATION ANALYTICS & EXPORT
# ==============================================================================
with tab3:
    if st.session_state.pipeline_results is None:
        st.info("Please run the Batch Curation Pipeline in Tab 2 to generate analytics and download SFT data.")
    else:
        results = st.session_state.pipeline_results
        
        # Summary KPI Box
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div class='glass-card-header'>Curation Pipeline KPI Metrics</div>", unsafe_allow_html=True)
        
        kpi_cols = st.columns(4)
        with kpi_cols[0]:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-val" style="color: #FFFFFF;">{results['total_problems']}</div>
                <div class="metric-label">Input Problems</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_cols[1]:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-val" style="color: #6C5CE7;">{results['correct_problems']}</div>
                <div class="metric-label">Correct Solutions Found</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_cols[2]:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-val" style="color: #00CEC9;">{results['curated_problems']}</div>
                <div class="metric-label">Final Curated SFT Count</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_cols[3]:
            curation_rate = (results['curated_problems'] / results['total_problems']) * 100 if results['total_problems'] > 0 else 0
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-val" style="color: #FD79A8;">{curation_rate:.1f}%</div>
                <div class="metric-label">Yield Rate</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Graphs and Charts
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<div class='glass-card-header'>Selected Template Distribution</div>", unsafe_allow_html=True)
            
            # Calculate template breakdown
            templates = [sol["template"] for sol in results["best_correct"][:results["curated_problems"]]]
            template_counts = pd.Series(templates).value_counts().reset_index()
            template_counts.columns = ["Template", "Count"]
            
            if not template_counts.empty:
                fig_pie = px.pie(
                    template_counts,
                    values="Count",
                    names="Template",
                    color="Template",
                    color_discrete_map={
                        "cot": "#6C5CE7",
                        "verification": "#00CEC9",
                        "alternative": "#FD79A8"
                    },
                    hole=0.4,
                    template="plotly_dark"
                )
                fig_pie.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=20, r=20, t=20, b=20),
                    showlegend=True
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("No curated solutions found to display template distribution.")
                
            st.markdown("</div>", unsafe_allow_html=True)
            
        with chart_col2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<div class='glass-card-header'>Score Distributions</div>", unsafe_allow_html=True)
            
            # Scores df
            score_data = []
            for sol in results["best_correct"][:results["curated_problems"]]:
                score_data.append({
                    "Problem": sol["problem"][:30],
                    "Composite": sol["composite_score"],
                    "Completeness": sol["scores"].get("completeness", 0),
                    "Verification": sol["scores"].get("verification", 0) if "verification" in sol["scores"] else 0,
                    "Novelty": sol["scores"].get("novelty", 0) if "novelty" in sol["scores"] else 0,
                })
            df_scores = pd.DataFrame(score_data)
            
            if not df_scores.empty:
                fig_box = px.box(
                    df_scores,
                    y=["Composite", "Completeness"],
                    template="plotly_dark",
                    color_discrete_sequence=["#6C5CE7", "#00CEC9"]
                )
                fig_box.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=20, r=20, t=20, b=20),
                    yaxis_title="Score"
                )
                st.plotly_chart(fig_box, use_container_width=True)
            else:
                st.info("No scores data to display.")
                
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Export Actions and Browsing
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div class='glass-card-header'>Browse & Download SFT Data</div>", unsafe_allow_html=True)
        
        # Download buttons row
        d_cols = st.columns(3)
        
        # Read the file data
        try:
            with open("output/curated_sft.jsonl", "r", encoding="utf-8") as f:
                sft_data_str = f.read()
            with open("output/evaluation_results.json", "r", encoding="utf-8") as f:
                eval_data_str = f.read()
            with open("output/generated_solutions.json", "r", encoding="utf-8") as f:
                gen_data_str = f.read()
        except:
            sft_data_str = ""
            eval_data_str = ""
            gen_data_str = ""
            
        with d_cols[0]:
            st.download_button(
                label="📥 Download Curated SFT Dataset (.jsonl)",
                data=sft_data_str,
                file_name="curated_sft_dataset.jsonl",
                mime="application/x-jsonlines",
                use_container_width=True
            )
        with d_cols[1]:
            st.download_button(
                label="📥 Download Evaluation Logs (.json)",
                data=eval_data_str,
                file_name="evaluation_results.json",
                mime="application/json",
                use_container_width=True
            )
        with d_cols[2]:
            st.download_button(
                label="📥 Download Raw Generations (.json)",
                data=gen_data_str,
                file_name="generated_solutions.json",
                mime="application/json",
                use_container_width=True
            )
            
        # SFT JSON Preview
        st.markdown("<br>**Curated SFT Examples Preview (JSON):**", unsafe_allow_html=True)
        st.json(results["sft_dataset"][:5])
        
        st.markdown("</div>", unsafe_allow_html=True)
