"""CSS theme definitions for the Constitutional Data Flywheel Streamlit dashboard."""

from __future__ import annotations

DASHBOARD_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0A0A16;
        color: #E2E8F0;
    }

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

    [data-testid="stSidebar"] {
        background-color: #0E0E22 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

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
"""
