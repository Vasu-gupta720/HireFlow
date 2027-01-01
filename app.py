"""Streamlit dashboard for AI-powered resume screening (Hackathon-grade PrepWise dark UI)."""
import html
import json
import streamlit as st
import pandas as pd

from database import (
    init_db, save_candidate, save_job, save_match,
    get_all_candidates, get_matches_for_job, get_jobs, clear_all
)
from resume_parser import parse_resume
from job_analyzer import parse_job_description
from matching_engine import rank_candidates
import ai_features
from vector_search import search_candidates, build_index
from clustering import cluster_candidates, describe_cluster
from rag_assistant import ask_recruiter_assistant, build_chunk_index

st.set_page_config(
    page_title="HireFlow — AI Talent Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)
init_db()


def esc(value) -> str:
    """Safely escape user/resume strings for HTML rendering."""
    return html.escape("" if value is None else str(value))


def initials(name: str) -> str:
    """Extract up to 2 uppercase initials for candidate avatar."""
    parts = [p for p in (name or "?").strip().split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def score_color(score: float) -> str:
    if score >= 70:
        return "#49DE50"
    if score >= 45:
        return "#CAC5FE"
    return "#F75353"


def svg_score_ring(score: float, size: int = 68) -> str:
    """Render a crisp SVG radial progress ring for match scores."""
    pct = max(0.0, min(100.0, float(score or 0)))
    r = 26
    circ = 2 * 3.14159 * r
    offset = circ * (1 - pct / 100.0)
    color = score_color(pct)
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" style="flex-shrink:0;">'
        f'<circle cx="32" cy="32" r="{r}" fill="none" stroke="#24273A" stroke-width="5.5"/>'
        f'<circle cx="32" cy="32" r="{r}" fill="none" stroke="{color}" stroke-width="5.5" '
        f'stroke-linecap="round" stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}" '
        f'transform="rotate(-90 32 32)"/>'
        f'<text x="32" y="36" text-anchor="middle" fill="#FFFFFF" font-size="13" font-weight="700">'
        f'{pct:.0f}%</text></svg>'
    )


# ---------------- Design System CSS (PrepWise Dark Glassmorphic) ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Mona+Sans:ital,wght@0,200..900;1,200..900&display=swap');

:root {
    --dark-100: #020408;
    --dark-200: #27282F;
    --dark-300: #242633;
    --card-top: #1A1C20;
    --card-bottom: #08090D;
    --cta-top: #171532;
    --primary-100: #DDDFFF;
    --primary-200: #CAC5FE;
    --light-100: #D6E0FF;
    --light-400: #6870A6;
    --light-800: #24273A;
    --success-100: #49DE50;
    --destructive-100: #F75353;
}

html, body, [class*="css"], .stApp {
    font-family: 'Mona Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    background-color: var(--dark-100) !important;
    color: var(--light-100) !important;
}

.stApp {
    background-image:
        radial-gradient(ellipse 75% 42% at 60% -8%, rgba(202, 197, 254, 0.14), transparent),
        radial-gradient(rgba(255, 255, 255, 0.035) 1px, transparent 1px);
    background-size: 100% 100%, 26px 26px;
}

/* Hide default Streamlit footer/menu, keep sidebar toggle reachable */
#MainMenu, footer {
    visibility: hidden;
    height: 0;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 1180px !important;
    padding-top: 1.4rem !important;
    padding-bottom: 4rem !important;
}

h1, h2, h3, h4 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}

/* Sidebar Rail */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D0F16 0%, #06070B 100%) !important;
    border-right: 1px solid rgba(202, 197, 254, 0.12) !important;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

.hf-nav-group {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    color: #6870A6;
    text-transform: uppercase;
    margin: 1rem 0 0.4rem 0.4rem;
}

.hf-brand-card {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.65rem 0.5rem 1rem 0.5rem;
    border-bottom: 1px solid rgba(75, 77, 79, 0.35);
    margin-bottom: 0.5rem;
}

.hf-logo-box {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(135deg, #FFFFFF 0%, #CAC5FE 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #020408;
    font-weight: 800;
    font-size: 1.1rem;
    box-shadow: 0 4px 18px rgba(202, 197, 254, 0.28);
    flex-shrink: 0;
}

.hf-brand-name {
    font-size: 1.25rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
}

.hf-brand-tag {
    font-size: 0.72rem;
    color: #CAC5FE;
    font-weight: 600;
}

/* Sidebar nav buttons */
[data-testid="stSidebar"] button[kind="secondary"],
[data-testid="stSidebar"] [data-testid="baseButton-secondary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    background: transparent !important;
    color: #D6E0FF !important;
    border: 1px solid transparent !important;
    border-radius: 12px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.5rem 0.85rem !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    min-height: 2.4rem !important;
    transition: all 0.16s ease !important;
}

[data-testid="stSidebar"] button[kind="secondary"]:hover,
[data-testid="stSidebar"] [data-testid="baseButton-secondary"]:hover,
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
    background: #1A1C26 !important;
    border-color: rgba(202, 197, 254, 0.16) !important;
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] button[kind="primary"],
[data-testid="stSidebar"] [data-testid="baseButton-primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, #CAC5FE 0%, #DDDFFF 100%) !important;
    color: #020408 !important;
    border: none !important;
    border-radius: 12px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.5rem 0.85rem !important;
    font-weight: 700 !important;
    font-size: 0.88rem !important;
    min-height: 2.4rem !important;
    box-shadow: 0 6px 20px rgba(202, 197, 254, 0.22) !important;
}

[data-testid="stSidebar"] button p {
    margin: 0 !important;
}

/* Main Action Buttons: Primary vs Secondary */
.main button[kind="primary"],
.main [data-testid="baseButton-primary"],
.main [data-testid="stBaseButton-primary"],
.stDownloadButton > button {
    background: #CAC5FE !important;
    color: #020408 !important;
    border: none !important;
    border-radius: 9999px !important;
    font-weight: 700 !important;
    padding: 0.5rem 1.4rem !important;
    min-height: 2.55rem !important;
    box-shadow: 0 4px 18px rgba(202, 197, 254, 0.2) !important;
    transition: all 0.16s ease !important;
}

.main button[kind="primary"]:hover,
.main [data-testid="baseButton-primary"]:hover,
.main [data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px);
}

.main button[kind="secondary"],
.main [data-testid="baseButton-secondary"],
.main [data-testid="stBaseButton-secondary"] {
    background: #27282F !important;
    color: #CAC5FE !important;
    border: 1px solid rgba(202, 197, 254, 0.22) !important;
    border-radius: 9999px !important;
    font-weight: 600 !important;
    padding: 0.45rem 1.25rem !important;
    min-height: 2.45rem !important;
}

.main button[kind="secondary"]:hover,
.main [data-testid="baseButton-secondary"]:hover,
.main [data-testid="stBaseButton-secondary"]:hover {
    background: #31333E !important;
    border-color: rgba(202, 197, 254, 0.45) !important;
}

/* Hero Banner */
.hf-hero {
    background: linear-gradient(135deg, #171532 0%, #0C0D16 55%, #08090D 100%);
    border: 1px solid rgba(202, 197, 254, 0.22);
    border-radius: 24px;
    padding: 1.85rem 2.25rem;
    margin-bottom: 1.35rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 2rem;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.48);
    position: relative;
    overflow: hidden;
}

.hf-hero::after {
    content: "";
    position: absolute;
    right: -60px;
    top: -60px;
    width: 240px;
    height: 240px;
    background: radial-gradient(circle, rgba(202, 197, 254, 0.16), transparent 70%);
    pointer-events: none;
}

.hf-hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(202, 197, 254, 0.13);
    color: #CAC5FE;
    border: 1px solid rgba(202, 197, 254, 0.28);
    border-radius: 9999px;
    padding: 0.26rem 0.85rem;
    font-size: 0.74rem;
    font-weight: 700;
    margin-bottom: 0.7rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.hf-hero h1 {
    font-size: 1.85rem !important;
    line-height: 1.2 !important;
    margin: 0 0 0.45rem 0 !important;
    color: #FFFFFF !important;
}

.hf-hero p {
    color: #D6E0FF;
    font-size: 0.96rem;
    line-height: 1.5;
    margin: 0;
    max-width: 660px;
}

/* Bento KPI Cards */
.hf-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.9rem;
    margin-bottom: 1.5rem;
}

@media (max-width: 900px) {
    .hf-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .hf-hero-graphic {
        display: none;
    }
}

.hf-kpi-card {
    background: linear-gradient(180deg, #1A1C20 0%, #08090D 100%);
    border: 1px solid rgba(75, 77, 79, 0.48);
    border-radius: 16px;
    padding: 1rem 1.2rem;
}

.hf-kpi-label {
    font-size: 0.76rem;
    color: #6870A6;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.35rem;
}

.hf-kpi-val {
    font-size: 1.55rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
}

.hf-kpi-sub {
    font-size: 0.78rem;
    color: #CAC5FE;
    margin-top: 0.3rem;
}

/* Gradient-Bordered Cards */
.hf-card-wrap {
    background: linear-gradient(180deg, rgba(202, 197, 254, 0.28) 0%, rgba(75, 77, 79, 0.16) 100%);
    padding: 1.5px;
    border-radius: 18px;
    margin-bottom: 1rem;
}

.hf-card {
    background: linear-gradient(180deg, #1A1C20 0%, #08090D 100%);
    border-radius: 17px;
    padding: 1.35rem 1.5rem;
    position: relative;
    overflow: hidden;
}

.hf-corner-badge {
    position: absolute;
    top: 0;
    right: 0;
    background: #24273A;
    color: #DDDFFF;
    padding: 0.38rem 0.95rem;
    border-bottom-left-radius: 12px;
    font-size: 0.78rem;
    font-weight: 700;
    border-left: 1px solid rgba(202, 197, 254, 0.16);
    border-bottom: 1px solid rgba(202, 197, 254, 0.16);
}

.hf-corner-badge.high {
    background: rgba(73, 222, 80, 0.15);
    color: #49DE50;
}

.hf-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
}

.hf-avatar {
    width: 48px;
    height: 48px;
    border-radius: 9999px;
    background: linear-gradient(135deg, #FFFFFF 0%, #CAC5FE 100%);
    color: #020408;
    font-weight: 800;
    font-size: 1rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.hf-card-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0 0 0.2rem 0;
}

.hf-card-sub {
    font-size: 0.85rem;
    color: #6870A6;
}

/* Progress bars */
.hf-bar-row {
    margin-top: 0.75rem;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
}

.hf-bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.75rem;
    color: #D6E0FF;
    margin-bottom: 0.25rem;
}

.hf-bar-track {
    height: 6px;
    background: #24273A;
    border-radius: 9999px;
    overflow: hidden;
}

.hf-bar-fill {
    height: 100%;
    border-radius: 9999px;
    background: linear-gradient(90deg, #CAC5FE 0%, #DDDFFF 100%);
}

/* Skill Tags & Pills */
.hf-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
    margin-top: 0.75rem;
}

.hf-tag {
    background: #24273A;
    color: #DDDFFF;
    border: 1px solid rgba(202, 197, 254, 0.18);
    border-radius: 9999px;
    padding: 0.22rem 0.72rem;
    font-size: 0.76rem;
    font-weight: 500;
}

.hf-tag-match {
    background: rgba(73, 222, 80, 0.1);
    color: #49DE50;
    border-color: rgba(73, 222, 80, 0.28);
}

.hf-tag-missing {
    background: rgba(247, 83, 83, 0.1);
    color: #F75353;
    border-color: rgba(247, 83, 83, 0.28);
}

.hf-list-item {
    padding: 0.55rem 0.75rem;
    background: #13151C;
    border: 1px solid rgba(75, 77, 79, 0.35);
    border-radius: 10px;
    margin-bottom: 0.45rem;
    font-size: 0.88rem;
    color: #D6E0FF;
    line-height: 1.45;
}

/* Inputs, Selectboxes, Uploader, Expanders, DataFrames */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
div[data-baseweb="select"] > div {
    background-color: #27282F !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(202, 197, 254, 0.18) !important;
    border-radius: 14px !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: #CAC5FE !important;
    box-shadow: 0 0 0 1px #CAC5FE !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(180deg, #1A1C20 0%, #08090D 100%) !important;
    border: 1.5px dashed rgba(202, 197, 254, 0.38) !important;
    border-radius: 18px !important;
    padding: 1.4rem !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(180deg, #1A1C20 0%, #08090D 100%);
    border: 1px solid rgba(75, 77, 79, 0.5);
    border-radius: 16px;
    padding: 1rem 1.2rem;
}

[data-testid="stMetricValue"] {
    color: #CAC5FE !important;
    font-weight: 800 !important;
}

[data-testid="stExpander"] {
    background: linear-gradient(180deg, #1A1C20 0%, #08090D 100%) !important;
    border: 1px solid rgba(75, 77, 79, 0.45) !important;
    border-radius: 16px !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(75, 77, 79, 0.45);
    border-radius: 16px;
    overflow: hidden;
}

[data-testid="stChatMessage"] {
    background: linear-gradient(180deg, #1A1C20 0%, #08090D 100%) !important;
    border: 1px solid rgba(75, 77, 79, 0.45) !important;
    border-radius: 16px !important;
    padding: 1rem 1.2rem !important;
    margin-bottom: 0.75rem !important;
}

hr {
    border-color: rgba(75, 77, 79, 0.35) !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------- Navigation State & Sidebar Rail ----------------
NAV_SECTIONS = [
    ("RECRUITMENT PIPELINE", [
        ("upload", "📤  Upload Resumes"),
        ("job", "📝  Job Description"),
        ("rankings", "🏆  Rankings"),
        ("compare", "⚖️  Compare Candidates"),
    ]),
    ("TALENT INTELLIGENCE", [
        ("detail", "👤  Candidate Detail"),
        ("search", "🔍  Semantic Search"),
        ("cluster", "🧩  Candidate Clustering"),
    ]),
    ("COPILOT & EXPORT", [
        ("chat", "🤖  AI Recruiter Chat"),
        ("export", "📥  Export Results"),
    ]),
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "upload"

all_candidates = get_all_candidates()
all_jobs = get_jobs()
ai_ready = ai_features.is_available()
avg_exp = (
    round(sum((c.get("years_experience") or 0) for c in all_candidates) / len(all_candidates), 1)
    if all_candidates else 0.0
)

with st.sidebar:
    st.markdown("""
    <div class="hf-brand-card">
        <div class="hf-logo-box">✦</div>
        <div>
            <div class="hf-brand-name">HireFlow</div>
            <div class="hf-brand-tag">AI Talent Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    for group_title, items in NAV_SECTIONS:
        st.markdown(f'<div class="hf-nav-group">{group_title}</div>', unsafe_allow_html=True)
        for key, label in items:
            is_active = st.session_state["active_page"] == key
            if st.button(
                label,
                key=f"nav_{key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = key
                st.rerun()

    st.divider()
    ai_dot = "#49DE50" if ai_ready else "#F75353"
    ai_text = "Gemini Flash Connected" if ai_ready else "Gemini Key Missing"
    st.markdown(f"""
    <div style="background:#12141C;border:1px solid rgba(75,77,79,0.4);border-radius:14px;padding:0.85rem;">
        <div style="font-size:0.72rem;color:#6870A6;font-weight:700;text-transform:uppercase;margin-bottom:0.45rem;">
            System Status
        </div>
        <div style="font-size:0.82rem;color:#D6E0FF;margin-bottom:0.3rem;">
            👥 <strong>{len(all_candidates)}</strong> Candidates Indexed
        </div>
        <div style="font-size:0.82rem;color:#D6E0FF;margin-bottom:0.3rem;">
            💼 <strong>{len(all_jobs)}</strong> Job Roles Saved
        </div>
        <div style="font-size:0.82rem;color:{ai_dot};font-weight:600;">
            ● {ai_text}
        </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------- Shared Hero + KPI Bento Strip ----------------
PAGE_META = {
    "upload": ("Pipeline • Step 1", "Ingest & Parse PDF Resumes",
               "Drop candidate resumes below. spaCy NER and regex extract contact info, skills, experience, education, and projects into SQLite."),
    "job": ("Pipeline • Step 2", "Define & Analyze Job Requirements",
            "Paste a target role description to automatically detect required skills, preferred skills, and minimum experience."),
    "rankings": ("Pipeline • Step 3", "Explainable AI Candidate Rankings",
                 "Weighted scoring combines Skill Match (50%), MiniLM Semantic Similarity (30%), and Experience Alignment (20%)."),
    "compare": ("Pipeline • Compare", "Side-by-Side Candidate Matrix",
                "Select up to 4 ranked candidates to compare scores, experience, matched skills, and gaps side by side."),
    "detail": ("Talent Intelligence", "Deep Candidate Dossier & AI Summary",
               "Inspect parsed credentials, skills, projects, and generate an executive Gemini summary when matched to a job."),
    "search": ("FAISS Vector Engine", "Natural-Language Semantic Search",
               "Search candidates by meaning and context rather than exact keyword overlap using 384-dim MiniLM embeddings."),
    "cluster": ("Unsupervised ML", "Automated Talent Pool Clustering",
                "Discover natural talent segments across your applicant pool using K-Means clustering and Silhouette optimization."),
    "chat": ("RAG Copilot • Gemini", "AI Recruiter Chat Assistant",
             "Ask questions in plain English. Responses are strictly grounded in FAISS-retrieved resume chunks with citations."),
    "export": ("Reports & Export", "Export Ranked Candidate Shortlists",
               "Review the scored leaderboard and download a clean CSV report for your hiring team."),
}

page = st.session_state["active_page"]
badge_txt, hero_title, hero_desc = PAGE_META[page]

st.markdown(f"""
<div class="hf-hero">
    <div>
        <span class="hf-hero-badge">✦ {esc(badge_txt)}</span>
        <h1>{esc(hero_title)}</h1>
        <p>{esc(hero_desc)}</p>
    </div>
    <div class="hf-hero-graphic">
        <svg width="150" height="118" viewBox="0 0 160 130" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="14" width="140" height="102" rx="20" fill="#14161F" stroke="url(#hfGrad)" stroke-width="2"/>
            <circle cx="48" cy="54" r="18" fill="#24273A" stroke="#CAC5FE" stroke-width="2"/>
            <path d="M40 54L46 60L58 48" stroke="#49DE50" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
            <rect x="78" y="40" width="52" height="8" rx="4" fill="#CAC5FE"/>
            <rect x="78" y="56" width="36" height="7" rx="3.5" fill="#6870A6"/>
            <rect x="30" y="88" width="100" height="8" rx="4" fill="#24273A"/>
            <rect x="30" y="88" width="72" height="8" rx="4" fill="url(#hfBar)"/>
            <defs>
                <linearGradient id="hfGrad" x1="10" y1="14" x2="150" y2="116" gradientUnits="userSpaceOnUse">
                    <stop stop-color="#CAC5FE"/>
                    <stop offset="1" stop-color="#4B4D4F" stop-opacity="0.25"/>
                </linearGradient>
                <linearGradient id="hfBar" x1="30" y1="88" x2="102" y2="88" gradientUnits="userSpaceOnUse">
                    <stop stop-color="#CAC5FE"/>
                    <stop offset="1" stop-color="#49DE50"/>
                </linearGradient>
            </defs>
        </svg>
    </div>
</div>
""", unsafe_allow_html=True)

ranked_count = len(st.session_state.get("rank_results", []))
top_score_str = (
    f"{st.session_state['rank_results'][0]['final_score']}%"
    if st.session_state.get("rank_results") else "—"
)

st.markdown(f"""
<div class="hf-kpi-grid">
    <div class="hf-kpi-card">
        <div class="hf-kpi-label">Candidate Pool</div>
        <div class="hf-kpi-val">{len(all_candidates)}</div>
        <div class="hf-kpi-sub">Parsed PDF profiles</div>
    </div>
    <div class="hf-kpi-card">
        <div class="hf-kpi-label">Saved Job Roles</div>
        <div class="hf-kpi-val">{len(all_jobs)}</div>
        <div class="hf-kpi-sub">Ready for matching</div>
    </div>
    <div class="hf-kpi-card">
        <div class="hf-kpi-label">Avg Experience</div>
        <div class="hf-kpi-val">{avg_exp} yrs</div>
        <div class="hf-kpi-sub">Across candidate pool</div>
    </div>
    <div class="hf-kpi-card">
        <div class="hf-kpi-label">Top Match Score</div>
        <div class="hf-kpi-val">{esc(top_score_str)}</div>
        <div class="hf-kpi-sub">{ranked_count} ranked this session</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# PAGE 1: UPLOAD RESUMES
# ==============================================================================
if page == "upload":
    col_up, col_guide = st.columns([1.45, 1], gap="large")
    with col_up:
        st.subheader("Upload Resumes (PDF)")
        files = st.file_uploader(
            "Select one or more PDF resumes",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("Process Resumes", type="primary") and files:
            progress = st.progress(0)
            for i, f in enumerate(files):
                try:
                    parsed = parse_resume(f, filename=f.name)
                    save_candidate(parsed)
                    st.success(f"✅ Parsed: {parsed['name']} ({f.name})")
                except Exception as e:
                    st.error(f"❌ Failed to parse {f.name}: {e}")
                progress.progress((i + 1) / len(files))
            st.success(f"Processed {len(files)} resume(s).")

    with col_guide:
        st.markdown("""
        <div class="hf-card-wrap">
            <div class="hf-card">
                <div class="hf-corner-badge">NLP Pipeline</div>
                <div class="hf-card-title">What happens on upload?</div>
                <div class="hf-card-sub">Automated extraction &amp; local indexing</div>
                <div class="hf-list-item">1. <strong>PDF Extraction</strong> via pdfplumber</div>
                <div class="hf-list-item">2. <strong>Entity &amp; Skill Parsing</strong> via spaCy NER + Regex</div>
                <div class="hf-list-item">3. <strong>SQLite Persistence</strong> for instant ranking &amp; search</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    candidates = get_all_candidates()
    header_l, header_r = st.columns([3, 1])
    with header_l:
        st.subheader(f"Candidate Database ({len(candidates)})")
    with header_r:
        if st.button("🗑️ Clear All Data", type="secondary", use_container_width=True):
            clear_all()
            st.rerun()

    if candidates:
        df = pd.DataFrame([{
            "Name": c["name"], "Email": c["email"], "Phone": c["phone"],
            "Years Exp": c["years_experience"], "File": c["filename"]
        } for c in candidates])
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No candidates in the database yet. Upload PDF resumes above to get started.")


# ==============================================================================
# PAGE 2: JOB DESCRIPTION
# ==============================================================================
elif page == "job":
    col_form, col_out = st.columns([1.25, 1], gap="large")
    with col_form:
        st.subheader("Add a Job Description")
        job_title = st.text_input("Job Title", placeholder="e.g. Senior AI / ML Engineer")
        jd_text = st.text_area(
            "Paste the job description",
            height=260,
            placeholder="Paste role responsibilities, required technical stack, preferred skills, and years of experience...",
        )
        analyze_clicked = st.button("Analyze Job Description", type="primary")

    with col_out:
        st.subheader("Extracted Requirements")
        if analyze_clicked and jd_text:
            parsed_job = parse_job_description(job_title or "Untitled Role", jd_text)
            job_id = save_job(parsed_job)
            st.session_state["last_job_id"] = job_id
            st.success(f"Job saved (ID {job_id})")
            m1, m2, m3 = st.columns(3)
            m1.metric("Required Skills", len(parsed_job["required_skills"]))
            m2.metric("Preferred Skills", len(parsed_job["preferred_skills"]))
            m3.metric("Min. Exp (yrs)", parsed_job["min_experience"])

            req_html = "".join(f'<span class="hf-tag">{esc(s)}</span>' for s in parsed_job["required_skills"])
            pref_html = "".join(f'<span class="hf-tag">{esc(s)}</span>' for s in parsed_job["preferred_skills"])
            st.markdown(f"""
            <div class="hf-card-wrap">
                <div class="hf-card">
                    <div class="hf-card-title">Skill Breakdown</div>
                    <div style="font-size:0.8rem;color:#CAC5FE;font-weight:700;margin-top:0.5rem;">REQUIRED</div>
                    <div class="hf-tags">{req_html or '<span style="color:#6870A6;">—</span>'}</div>
                    <div style="font-size:0.8rem;color:#6870A6;font-weight:700;margin-top:0.9rem;">PREFERRED</div>
                    <div class="hf-tags">{pref_html or '<span style="color:#6870A6;">—</span>'}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="hf-card-wrap">
                <div class="hf-card">
                    <div class="hf-card-title">Awaiting Job Description</div>
                    <div class="hf-card-sub">
                        Fill out the role title and paste a job description on the left, then click
                        <strong>Analyze Job Description</strong> to inspect extracted skills and experience.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    jobs = get_jobs()
    if jobs:
        st.subheader(f"Saved Jobs ({len(jobs)})")
        j_cols = st.columns(2)
        for idx, j in enumerate(jobs):
            req_cnt = len(json.loads(j["required_skills"])) if j.get("required_skills") else 0
            pref_cnt = len(json.loads(j["preferred_skills"])) if j.get("preferred_skills") else 0
            with j_cols[idx % 2]:
                st.markdown(f"""
                <div class="hf-card-wrap">
                    <div class="hf-card">
                        <div class="hf-corner-badge">ID #{esc(j['id'])}</div>
                        <div class="hf-card-title">{esc(j['title'])}</div>
                        <div class="hf-card-sub">Min experience: {esc(j['min_experience'])} yrs</div>
                        <div class="hf-tags">
                            <span class="hf-tag">{req_cnt} Required Skills</span>
                            <span class="hf-tag">{pref_cnt} Preferred Skills</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)


# ==============================================================================
# PAGE 3: RANKINGS
# ==============================================================================
elif page == "rankings":
    st.subheader("Candidate Rankings")
    jobs = get_jobs()
    if not jobs:
        st.info("Add a job description first.")
    else:
        job_options = {f"#{j['id']} — {j['title']}": j for j in jobs}
        c_sel, c_btn = st.columns([3, 1])
        with c_sel:
            selected_label = st.selectbox("Select job", list(job_options.keys()))
        with c_btn:
            st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
            run_clicked = st.button("Run Matching", type="primary", use_container_width=True)

        selected_job = job_options[selected_label]

        if run_clicked:
            candidates = get_all_candidates()
            if not candidates:
                st.warning("No candidates uploaded yet.")
            else:
                cand_clean = [{
                    **c,
                    "skills": json.loads(c["skills"]),
                    "education": json.loads(c["education"]),
                } for c in candidates]
                job_clean = {
                    **selected_job,
                    "required_skills": json.loads(selected_job["required_skills"]),
                    "preferred_skills": json.loads(selected_job["preferred_skills"]),
                }
                with st.spinner("Computing skill, semantic & experience scores..."):
                    results = rank_candidates(cand_clean, job_clean)
                for r in results:
                    save_match({
                        "candidate_id": r["candidate"]["id"],
                        "job_id": selected_job["id"],
                        **{k: r[k] for k in (
                            "final_score", "skill_score", "semantic_score",
                            "experience_score", "matched_skills", "missing_skills")}
                    })
                st.session_state["rank_results"] = results
                st.success("Matching complete.")

        if "rank_results" in st.session_state:
            results = st.session_state["rank_results"]
            st.markdown("### Top Candidates")
            cols = st.columns(2)
            for i, r in enumerate(results[:6]):
                c = r["candidate"]
                ring = svg_score_ring(r["final_score"])
                matched_html = "".join(
                    f'<span class="hf-tag hf-tag-match">✓ {esc(s)}</span>' for s in r["matched_skills"][:5]
                )
                missing_html = "".join(
                    f'<span class="hf-tag hf-tag-missing">✕ {esc(s)}</span>' for s in r["missing_skills"][:3]
                )
                with cols[i % 2]:
                    st.markdown(f"""
                    <div class="hf-card-wrap">
                        <div class="hf-card">
                            <div class="hf-card-header">
                                <div style="display:flex;align-items:center;gap:0.85rem;min-width:0;">
                                    <div class="hf-avatar">{esc(initials(c['name']))}</div>
                                    <div style="min-width:0;">
                                        <div class="hf-card-title">#{i + 1} {esc(c['name'])}</div>
                                        <div class="hf-card-sub">{esc(c['email'])} • {esc(c['years_experience'])} yrs exp</div>
                                    </div>
                                </div>
                                {ring}
                            </div>
                            <div class="hf-bar-row">
                                <div>
                                    <div class="hf-bar-label"><span>Skills</span><strong>{esc(r['skill_score'])}%</strong></div>
                                    <div class="hf-bar-track"><div class="hf-bar-fill" style="width:{min(100, float(r['skill_score']))}%;"></div></div>
                                </div>
                                <div>
                                    <div class="hf-bar-label"><span>Semantic</span><strong>{esc(r['semantic_score'])}%</strong></div>
                                    <div class="hf-bar-track"><div class="hf-bar-fill" style="width:{min(100, float(r['semantic_score']))}%;"></div></div>
                                </div>
                                <div>
                                    <div class="hf-bar-label"><span>Experience</span><strong>{esc(r['experience_score'])}%</strong></div>
                                    <div class="hf-bar-track"><div class="hf-bar-fill" style="width:{min(100, float(r['experience_score']))}%;"></div></div>
                                </div>
                            </div>
                            <div class="hf-tags">{matched_html}{missing_html}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("### Full Leaderboard")
            df = pd.DataFrame([{
                "Rank": i + 1,
                "Name": r["candidate"]["name"],
                "Final Score": r["final_score"],
                "Skill Score": r["skill_score"],
                "Semantic Score": r["semantic_score"],
                "Experience Score": r["experience_score"],
                "Matched Skills": ", ".join(r["matched_skills"][:6]),
                "Missing Skills": ", ".join(r["missing_skills"][:6]),
            } for i, r in enumerate(results)])
            st.dataframe(df, use_container_width=True)


# ==============================================================================
# PAGE 4: CANDIDATE DETAIL
# ==============================================================================
elif page == "detail":
    st.subheader("Candidate Detail")
    candidates = get_all_candidates()
    if candidates:
        names = {f"{c['name']} ({c['filename']})": c for c in candidates}
        choice = st.selectbox("Select candidate", list(names.keys()))
        c = names[choice]
        skills_list = json.loads(c["skills"])
        edu_list = json.loads(c["education"])
        cert_list = json.loads(c["certifications"])
        exp_list = json.loads(c["experience"])
        proj_list = json.loads(c["projects"])

        match = None
        if "rank_results" in st.session_state:
            match = next((r for r in st.session_state["rank_results"]
                          if r["candidate"]["id"] == c["id"]), None)

        ring_html = svg_score_ring(match["final_score"], 72) if match else ""
        skill_tags = "".join(f'<span class="hf-tag">{esc(s)}</span>' for s in skills_list)

        st.markdown(f"""
        <div class="hf-card-wrap">
            <div class="hf-card">
                <div class="hf-card-header">
                    <div style="display:flex;align-items:center;gap:1rem;">
                        <div class="hf-avatar" style="width:58px;height:58px;font-size:1.15rem;">
                            {esc(initials(c['name']))}
                        </div>
                        <div>
                            <div class="hf-card-title" style="font-size:1.35rem;">{esc(c['name'])}</div>
                            <div class="hf-card-sub">
                                📧 {esc(c['email'])} &nbsp;•&nbsp; 📱 {esc(c['phone'])} &nbsp;•&nbsp;
                                ⏱️ {esc(c['years_experience'])} yrs exp &nbsp;•&nbsp; 📄 {esc(c['filename'])}
                            </div>
                        </div>
                    </div>
                    {ring_html}
                </div>
                <div class="hf-tags">{skill_tags or '<span style="color:#6870A6;">No skills extracted</span>'}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if ai_features.is_available() and match:
            if st.button("✨ Generate AI Summary", type="primary"):
                with st.spinner("Generating Gemini recruiter summary..."):
                    summary = ai_features.summarize_candidate(
                        {**c, "skills": skills_list, "education": edu_list}, match
                    )
                st.markdown(f"""
                <div class="hf-card-wrap">
                    <div class="hf-card" style="background:linear-gradient(135deg,#171532 0%,#08090D 100%);">
                        <div class="hf-corner-badge">Gemini AI Summary</div>
                        <div class="hf-card-title">Executive Fit Assessment</div>
                        <p style="color:#D6E0FF;line-height:1.65;margin-top:0.65rem;">{esc(summary)}</p>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        col1, col2 = st.columns(2, gap="large")
        with col1:
            edu_items = "".join(f'<div class="hf-list-item">{esc(e)}</div>' for e in edu_list)
            cert_items = "".join(f'<div class="hf-list-item">{esc(cert)}</div>' for cert in cert_list)
            st.markdown(f"""
            <div class="hf-card-wrap"><div class="hf-card">
                <div class="hf-card-title">🎓 Education</div>
                <div style="margin-top:0.75rem;">{edu_items or '<div class="hf-card-sub">No education entries extracted.</div>'}</div>
            </div></div>
            <div class="hf-card-wrap"><div class="hf-card">
                <div class="hf-card-title">🏅 Certifications</div>
                <div style="margin-top:0.75rem;">{cert_items or '<div class="hf-card-sub">No certifications extracted.</div>'}</div>
            </div></div>
            """, unsafe_allow_html=True)

        with col2:
            exp_items = "".join(f'<div class="hf-list-item">{esc(e)}</div>' for e in exp_list)
            proj_items = "".join(f'<div class="hf-list-item">{esc(p)}</div>' for p in proj_list)
            st.markdown(f"""
            <div class="hf-card-wrap"><div class="hf-card">
                <div class="hf-card-title">💼 Experience</div>
                <div style="margin-top:0.75rem;">{exp_items or '<div class="hf-card-sub">No experience entries extracted.</div>'}</div>
            </div></div>
            <div class="hf-card-wrap"><div class="hf-card">
                <div class="hf-card-title">🚀 Projects</div>
                <div style="margin-top:0.75rem;">{proj_items or '<div class="hf-card-sub">No project entries extracted.</div>'}</div>
            </div></div>
            """, unsafe_allow_html=True)
    else:
        st.info("No candidates yet. Upload resumes first.")


# ==============================================================================
# PAGE 5: COMPARE CANDIDATES
# ==============================================================================
elif page == "compare":
    st.subheader("Compare Candidates")
    if "rank_results" in st.session_state:
        results = st.session_state["rank_results"]
        names = [r["candidate"]["name"] for r in results]
        chosen = st.multiselect("Pick candidates to compare", names, max_selections=4)
        if chosen:
            selected = [r for r in results if r["candidate"]["name"] in chosen]
            cmp_cols = st.columns(len(selected))
            for idx, r in enumerate(selected):
                c = r["candidate"]
                with cmp_cols[idx]:
                    st.markdown(f"""
                    <div class="hf-card-wrap">
                        <div class="hf-card" style="text-align:center;">
                            <div style="display:flex;justify-content:center;margin-bottom:0.6rem;">
                                {svg_score_ring(r['final_score'], 74)}
                            </div>
                            <div class="hf-card-title">{esc(c['name'])}</div>
                            <div class="hf-card-sub">{esc(c['years_experience'])} yrs exp</div>
                            <div style="text-align:left;margin-top:0.85rem;">
                                <div class="hf-bar-label"><span>Skills</span><strong>{esc(r['skill_score'])}%</strong></div>
                                <div class="hf-bar-track"><div class="hf-bar-fill" style="width:{min(100, float(r['skill_score']))}%;"></div></div>
                                <div class="hf-bar-label" style="margin-top:0.45rem;"><span>Semantic</span><strong>{esc(r['semantic_score'])}%</strong></div>
                                <div class="hf-bar-track"><div class="hf-bar-fill" style="width:{min(100, float(r['semantic_score']))}%;"></div></div>
                                <div class="hf-bar-label" style="margin-top:0.45rem;"><span>Experience</span><strong>{esc(r['experience_score'])}%</strong></div>
                                <div class="hf-bar-track"><div class="hf-bar-fill" style="width:{min(100, float(r['experience_score']))}%;"></div></div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            df = pd.DataFrame([{
                "Name": r["candidate"]["name"],
                "Final Score": r["final_score"],
                "Skill Score": r["skill_score"],
                "Semantic Score": r["semantic_score"],
                "Experience Score": r["experience_score"],
                "Years Exp": r["candidate"]["years_experience"],
                "Matched Skills": ", ".join(r["matched_skills"]),
                "Missing Skills": ", ".join(r["missing_skills"]),
            } for r in selected])
            st.dataframe(df.set_index("Name").T, use_container_width=True)
    else:
        st.info("Run matching in the Rankings section first.")


# ==============================================================================
# PAGE 6: EXPORT
# ==============================================================================
elif page == "export":
    st.subheader("Export Results")
    if "rank_results" in st.session_state:
        results = st.session_state["rank_results"]
        df = pd.DataFrame([{
            "Rank": i + 1, "Name": r["candidate"]["name"],
            "Email": r["candidate"]["email"], "Final Score": r["final_score"],
            "Skill Score": r["skill_score"], "Semantic Score": r["semantic_score"],
            "Experience Score": r["experience_score"],
            "Matched Skills": ", ".join(r["matched_skills"]),
            "Missing Skills": ", ".join(r["missing_skills"]),
        } for i, r in enumerate(results)])
        csv = df.to_csv(index=False).encode("utf-8")

        c1, c2 = st.columns([3, 1])
        with c1:
            st.caption(f"Ready to export {len(results)} ranked candidate(s) with full score breakdowns.")
        with c2:
            st.download_button(
                "📥 Download CSV",
                csv,
                "candidate_rankings.csv",
                "text/csv",
                type="primary",
                use_container_width=True,
            )
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Nothing to export yet — run matching in Rankings first.")


# ==============================================================================
# PAGE 7: SEMANTIC SEARCH (FAISS)
# ==============================================================================
elif page == "search":
    st.subheader("🔍 Semantic Candidate Search")
    candidates = get_all_candidates()
    if not candidates:
        st.info("Upload resumes first before searching.")
    else:
        col_a, col_b = st.columns([3, 1])
        with col_a:
            query = st.text_area(
                "Search query",
                height=110,
                placeholder="e.g. Machine learning engineer with PyTorch, RAG, and computer vision experience",
            )
        with col_b:
            top_k = st.number_input("Results to return", min_value=1, max_value=20, value=5)
            rebuild = st.checkbox(
                "Rebuild index",
                value=False,
                help="Check this after uploading new resumes so they're included in search.",
            )

        if st.button("Search", type="primary"):
            if not query.strip():
                st.warning("Please enter a search query.")
            else:
                try:
                    if rebuild:
                        with st.spinner("Rebuilding FAISS index..."):
                            build_index()
                    with st.spinner("Searching..."):
                        results = search_candidates(query, k=int(top_k))

                    if not results:
                        st.info("No matching candidates found.")
                    else:
                        for idx, r in enumerate(results):
                            c = r["candidate"]
                            skills = json.loads(c["skills"]) if c.get("skills") else []
                            skill_tags = "".join(
                                f'<span class="hf-tag">{esc(s)}</span>' for s in skills[:10]
                            )
                            st.markdown(f"""
                            <div class="hf-card-wrap">
                                <div class="hf-card">
                                    <div class="hf-card-header">
                                        <div style="display:flex;align-items:center;gap:0.85rem;">
                                            <div class="hf-avatar">{esc(initials(c['name']))}</div>
                                            <div>
                                                <div class="hf-card-title">#{idx + 1} {esc(c['name'])}</div>
                                                <div class="hf-card-sub">
                                                    {esc(c['email'])} &nbsp;|&nbsp; {esc(c['phone'])}
                                                </div>
                                            </div>
                                        </div>
                                        {svg_score_ring(r['similarity'])}
                                    </div>
                                    <div class="hf-tags">{skill_tags or '<span style="color:#6870A6;">—</span>'}</div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                except ValueError as ve:
                    st.warning(str(ve))
                except RuntimeError as re_err:
                    st.error(f"Search error: {re_err}")
                except Exception as e:
                    st.error(f"Unexpected error during search: {e}")


# ==============================================================================
# PAGE 8: CANDIDATE CLUSTERING
# ==============================================================================
elif page == "cluster":
    st.subheader("🧩 Candidate Clustering")
    candidates = get_all_candidates()
    if len(candidates) < 2:
        st.info("Need at least 2 candidates in the database to run clustering.")
    else:
        c_opt, c_btn = st.columns([3, 1])
        with c_opt:
            auto_k = st.checkbox("Auto-select number of clusters", value=True)
            manual_k = None
            if not auto_k:
                max_k = max(2, len(candidates) - 1)
                manual_k = st.slider(
                    "Number of clusters",
                    min_value=2,
                    max_value=min(10, max_k),
                    value=min(3, max_k),
                )
        with c_btn:
            run_cluster = st.button("Run Clustering", type="primary", use_container_width=True)

        if run_cluster:
            try:
                with st.spinner("Clustering candidates..."):
                    result = cluster_candidates(candidates, n_clusters=None if auto_k else manual_k)

                st.success(
                    f"Found {result['n_clusters']} cluster(s)"
                    + (f" (silhouette score: {result['silhouette_score']})"
                       if result["silhouette_score"] is not None else "")
                )

                cl_cols = st.columns(2)
                for idx, (cluster_id, members) in enumerate(sorted(result["clusters"].items())):
                    summary = describe_cluster(members)
                    skill_tags = "".join(
                        f'<span class="hf-tag">{esc(s)}</span>' for s in summary["top_skills"]
                    )
                    member_rows = "".join(
                        f'<div class="hf-list-item">👤 <strong>{esc(m["name"])}</strong> '
                        f'<span style="color:#6870A6;">({esc(m["email"])})</span></div>'
                        for m in members
                    )
                    with cl_cols[idx % 2]:
                        st.markdown(f"""
                        <div class="hf-card-wrap">
                            <div class="hf-card">
                                <div class="hf-corner-badge">{summary['size']} candidate(s)</div>
                                <div class="hf-card-title">Cluster {cluster_id + 1}</div>
                                <div class="hf-card-sub">Average experience: {summary['avg_experience']} yrs</div>
                                <div class="hf-tags">{skill_tags or '<span style="color:#6870A6;">—</span>'}</div>
                                <div style="margin-top:0.9rem;">{member_rows}</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
            except ValueError as ve:
                st.warning(str(ve))
            except RuntimeError as re_err:
                st.error(f"Clustering error: {re_err}")
            except Exception as e:
                st.error(f"Unexpected error during clustering: {e}")


# ==============================================================================
# PAGE 9: AI RECRUITER CHAT (RAG)
# ==============================================================================
elif page == "chat":
    st.subheader("🤖 AI Recruiter Chat")
    if not ai_features.is_available():
        st.warning("Set the `GEMINI_API_KEY` environment variable to enable this feature.")
    else:
        candidates = get_all_candidates()
        if not candidates:
            st.info("Upload resumes first.")
        else:
            col_a, col_b, col_c = st.columns([2.5, 1.2, 1])
            with col_a:
                st.caption(f"{len(candidates)} candidate(s) available in the RAG knowledge base.")
            with col_b:
                if st.button("🔄 Rebuild chunk index", type="secondary", use_container_width=True):
                    try:
                        with st.spinner("Re-indexing resume chunks..."):
                            build_chunk_index(candidates)
                        st.success("Chunk index rebuilt.")
                    except Exception as e:
                        st.error(f"Failed to rebuild index: {e}")
            with col_c:
                if st.session_state.get("chat_history") and st.button(
                    "🗑️ Clear chat", type="secondary", use_container_width=True
                ):
                    st.session_state["chat_history"] = []
                    st.rerun()

            if "chat_history" not in st.session_state:
                st.session_state["chat_history"] = []

            if not st.session_state["chat_history"]:
                st.markdown("""
                <div class="hf-card-wrap">
                    <div class="hf-card">
                        <div class="hf-card-title">Try asking HireFlow Copilot</div>
                        <div class="hf-tags">
                            <span class="hf-tag">"Who has the strongest NLP or LLM background?"</span>
                            <span class="hf-tag">"Which candidates have led engineering teams?"</span>
                            <span class="hf-tag">"Compare top candidates with Python &amp; AWS experience"</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            for turn in st.session_state["chat_history"]:
                with st.chat_message("user"):
                    st.write(turn["question"])
                with st.chat_message("assistant"):
                    st.write(turn["answer"])
                    if turn["sources"]:
                        with st.expander(f"📎 {len(turn['sources'])} source(s) used"):
                            for s in turn["sources"]:
                                st.caption(
                                    f"**{s['name']}** ({s['email']}) — similarity {s['similarity']}%"
                                )
                                st.text(s["chunk_text"][:300] + ("..." if len(s["chunk_text"]) > 300 else ""))

            question = st.chat_input("e.g. Which candidates have led a team before?")
            if question:
                with st.chat_message("user"):
                    st.write(question)
                with st.chat_message("assistant"):
                    with st.spinner("Retrieving relevant resumes and generating answer..."):
                        result = ask_recruiter_assistant(question, k=6)
                    st.write(result["answer"])
                    if result["sources"]:
                        with st.expander(f"📎 {len(result['sources'])} source(s) used"):
                            for s in result["sources"]:
                                st.caption(
                                    f"**{s['name']}** ({s['email']}) — similarity {s['similarity']}%"
                                )
                                st.text(s["chunk_text"][:300] + ("..." if len(s["chunk_text"]) > 300 else ""))

                st.session_state["chat_history"].append({
                    "question": question,
                    "answer": result["answer"],
                    "sources": result["sources"],
                })
                st.rerun()
