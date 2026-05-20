import streamlit as st
import pdfplumber
import re
import math
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResumeIQ · AI Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #12121a;
    --surface2: #1a1a26;
    --border: #2a2a3d;
    --accent: #7c6af7;
    --accent2: #f7736a;
    --accent3: #4ade80;
    --text: #e8e8f0;
    --muted: #6b6b8a;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: var(--surface) !important; }

.block-container {
    padding: 2rem 3rem !important;
    max-width: 1200px !important;
}

/* Hero */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, rgba(124,106,247,0.2), rgba(247,115,106,0.2));
    border: 1px solid var(--border);
    border-radius: 100px;
    padding: 6px 18px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: var(--accent);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 1.2rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 3.8rem;
    font-weight: 800;
    line-height: 1.05;
    margin: 0 0 0.8rem;
    background: linear-gradient(135deg, #ffffff 30%, var(--accent) 70%, var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero p {
    color: var(--muted);
    font-size: 1.05rem;
    font-weight: 300;
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.6;
}

/* Cards */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.6rem;
    margin-bottom: 1.2rem;
    transition: border-color 0.2s;
}
.card:hover { border-color: var(--accent); }
.card-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.6rem;
}
.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
}

/* Score display */
.score-ring-wrap {
    display: flex;
    align-items: center;
    gap: 2rem;
    padding: 1.4rem;
    background: var(--surface2);
    border-radius: 14px;
    border: 1px solid var(--border);
}
.score-number {
    font-family: 'Syne', sans-serif;
    font-size: 4rem;
    font-weight: 800;
    line-height: 1;
}
.score-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    color: var(--muted);
    text-transform: uppercase;
    margin-top: 4px;
}
.score-desc { font-size: 0.9rem; color: var(--muted); max-width: 260px; }

/* Skill pill */
.pill-wrap { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.pill {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 100px;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    font-weight: 500;
}
.pill-found { background: rgba(74,222,128,0.12); border: 1px solid rgba(74,222,128,0.3); color: #4ade80; }
.pill-missing { background: rgba(247,115,106,0.12); border: 1px solid rgba(247,115,106,0.3); color: #f7736a; }
.pill-neutral { background: rgba(124,106,247,0.12); border: 1px solid rgba(124,106,247,0.3); color: #a89cf8; }

/* Section header */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    margin: 2rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* Upload zone */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--border) !important;
    border-radius: 14px !important;
    background: var(--surface) !important;
    transition: border-color 0.2s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
}

/* Textarea */
textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}
textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(124,106,247,0.15) !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), #5b4fd4) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    padding: 0.75rem 2.5rem !important;
    letter-spacing: 0.03em !important;
    transition: all 0.2s !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(124,106,247,0.35) !important;
}

/* Metric */
[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important;
    font-size: 2rem !important;
    color: var(--accent) !important;
}
[data-testid="stMetricLabel"] {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.7rem !important;
    color: var(--muted) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}

/* Divider */
hr { border-color: var(--border) !important; }

/* Progress bar */
.stProgress > div > div { background: var(--accent) !important; border-radius: 100px !important; }

/* Tabs */
[data-baseweb="tab-list"] { background: var(--surface) !important; border-radius: 12px !important; border: 1px solid var(--border) !important; }
[data-baseweb="tab"] { color: var(--muted) !important; font-family: 'DM Sans', sans-serif !important; }
[aria-selected="true"] { color: var(--text) !important; background: var(--surface2) !important; border-radius: 10px !important; }

/* Expander */
[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

/* Info/warning boxes */
.stAlert { border-radius: 12px !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Skill database ────────────────────────────────────────────────────────────
TECH_SKILLS = {
    "Programming Languages": [
        "python", "javascript", "typescript", "java", "c++", "c#", "golang", "go",
        "rust", "kotlin", "swift", "scala", "r", "matlab", "php", "ruby", "perl",
        "bash", "shell", "powershell", "sql", "nosql", "html", "css", "xml", "yaml"
    ],
    "Frameworks & Libraries": [
        "react", "angular", "vue", "nextjs", "django", "flask", "fastapi", "spring",
        "express", "nodejs", "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn",
        "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly", "opencv",
        "huggingface", "transformers", "langchain", "streamlit", "gradio", "fastai",
        "xgboost", "lightgbm", "catboost", "spark", "hadoop", "kafka", "celery"
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "google cloud", "kubernetes", "docker", "terraform",
        "ansible", "jenkins", "gitlab", "github actions", "circleci", "helm",
        "prometheus", "grafana", "elasticsearch", "kibana", "logstash", "nginx",
        "apache", "redis", "rabbitmq", "microservices", "serverless", "lambda",
        "ec2", "s3", "rds", "dynamodb", "bigquery", "databricks", "airflow"
    ],
    "Data & ML": [
        "machine learning", "deep learning", "nlp", "computer vision", "data science",
        "data engineering", "etl", "data pipeline", "feature engineering", "model training",
        "hyperparameter tuning", "a/b testing", "statistics", "regression", "classification",
        "clustering", "neural networks", "cnn", "rnn", "lstm", "transformer", "bert",
        "gpt", "llm", "rag", "vector database", "embedding", "fine-tuning",
        "reinforcement learning", "time series", "forecasting", "anomaly detection"
    ],
    "Databases": [
        "postgresql", "mysql", "sqlite", "mongodb", "cassandra", "redis", "neo4j",
        "oracle", "sql server", "snowflake", "redshift", "hive", "presto", "spark sql",
        "firestore", "supabase", "planetscale"
    ],
    "Tools & Practices": [
        "git", "agile", "scrum", "kanban", "jira", "confluence", "docker", "linux",
        "rest api", "graphql", "grpc", "oauth", "jwt", "ci/cd", "tdd", "bdd",
        "unit testing", "integration testing", "code review", "pair programming",
        "design patterns", "solid principles", "clean code", "refactoring"
    ],
    "Soft Skills": [
        "leadership", "communication", "teamwork", "problem solving", "analytical",
        "project management", "stakeholder management", "mentoring", "documentation",
        "collaboration", "adaptability", "critical thinking", "time management"
    ]
}

ALL_SKILLS = []
for skills in TECH_SKILLS.values():
    ALL_SKILLS.extend(skills)

STOPWORDS = {
    "a","about","above","after","again","against","all","am","an","and","any","are",
    "as","at","be","because","been","before","being","below","between","both","but",
    "by","can","could","did","do","does","doing","down","during","each","few","for",
    "from","further","get","had","has","have","having","he","her","here","him","his",
    "how","i","if","in","into","is","it","its","itself","just","me","more","most",
    "my","myself","no","nor","not","now","of","off","on","once","only","or","other",
    "our","out","over","own","s","same","she","should","so","some","such","t","than",
    "that","the","their","them","then","there","these","they","this","those","through",
    "to","too","under","until","up","us","very","was","we","were","what","when","where",
    "which","while","who","will","with","would","you","your"
}

# ── Core Functions ────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s\+\#]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_skills(text):
    norm = normalize_text(text)
    found = {}
    for category, skills in TECH_SKILLS.items():
        found[category] = []
        for skill in skills:
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            if re.search(pattern, norm):
                found[category].append(skill)
    return found

def compute_ats_score(resume_text, jd_text, resume_skills_flat, jd_skills_flat):
    scores = {}

    # 1. Keyword / TF-IDF similarity
    try:
        vec = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        tfidf = vec.fit_transform([resume_text, jd_text])
        tfidf_score = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
    except Exception:
        tfidf_score = 0.0
    scores["Keyword Match"] = round(tfidf_score * 100, 1)

    # 2. Skill coverage
    if jd_skills_flat:
        matched = set(resume_skills_flat) & set(jd_skills_flat)
        skill_score = len(matched) / len(jd_skills_flat)
    else:
        skill_score = 0.5
    scores["Skill Coverage"] = round(skill_score * 100, 1)

    # 3. Length / content richness
    word_count = len(resume_text.split())
    length_score = min(word_count / 600, 1.0)
    scores["Content Richness"] = round(length_score * 100, 1)

    # 4. Section detection
    sections = ["experience", "education", "skills", "projects", "summary",
                "objective", "certifications", "achievements", "awards"]
    norm_resume = resume_text.lower()
    found_sections = sum(1 for s in sections if s in norm_resume)
    section_score = min(found_sections / 5, 1.0)
    scores["Structure"] = round(section_score * 100, 1)

    # 5. Action verbs
    action_verbs = ["developed","built","designed","implemented","led","managed",
                    "created","improved","optimized","deployed","collaborated",
                    "architected","engineered","automated","analyzed","delivered",
                    "achieved","increased","reduced","launched","mentored"]
    found_verbs = sum(1 for v in action_verbs if v in norm_resume)
    verb_score = min(found_verbs / 8, 1.0)
    scores["Action Language"] = round(verb_score * 100, 1)

    weights = {
        "Keyword Match": 0.35,
        "Skill Coverage": 0.30,
        "Content Richness": 0.10,
        "Structure": 0.15,
        "Action Language": 0.10,
    }
    total = sum(scores[k] * weights[k] for k in scores)
    return round(total, 1), scores

def get_score_color(score):
    if score >= 75: return "#4ade80"
    if score >= 50: return "#facc15"
    return "#f7736a"

def get_score_label(score):
    if score >= 80: return "Excellent Match ✦"
    if score >= 65: return "Strong Match"
    if score >= 50: return "Moderate Match"
    if score >= 35: return "Weak Match"
    return "Poor Match"

def flat_skills(skill_dict):
    result = []
    for skills in skill_dict.values():
        result.extend(skills)
    return result

# ── UI ─────────────────────────────────────────────────────────────────────────

# Hero
st.markdown("""
<div class="hero">
    <div class="hero-badge">⚡ Powered by NLP + ML</div>
    <h1>Resume<br/>Analyzer</h1>
    <p>Upload your resume, paste the job description, and get your ATS score with actionable insights.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Input columns
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('<div class="section-header">📄 Your Resume</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drop your PDF resume here",
        type=["pdf"],
        label_visibility="collapsed"
    )
    if uploaded_file:
        st.success(f"✓ Loaded: **{uploaded_file.name}**")

with col2:
    st.markdown('<div class="section-header">📋 Job Description</div>', unsafe_allow_html=True)
    jd_text_input = st.text_area(
        "Paste the full job description",
        placeholder="Paste the job description here...\n\nInclude requirements, responsibilities, and qualifications for the most accurate analysis.",
        height=220,
        label_visibility="collapsed"
    )

st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    analyze_btn = st.button("⚡ Analyze My Resume", use_container_width=True)

# ── Analysis ──────────────────────────────────────────────────────────────────
if analyze_btn:
    if not uploaded_file:
        st.error("Please upload your resume PDF.")
    elif not jd_text_input.strip():
        st.error("Please paste a job description.")
    else:
        with st.spinner("Analyzing your resume…"):
            # Extract
            resume_text = extract_text_from_pdf(uploaded_file)
            jd_text = jd_text_input

            resume_skills = extract_skills(resume_text)
            jd_skills = extract_skills(jd_text)

            resume_flat = flat_skills(resume_skills)
            jd_flat = flat_skills(jd_skills)

            matched_skills = list(set(resume_flat) & set(jd_flat))
            missing_skills = list(set(jd_flat) - set(resume_flat))
            bonus_skills = list(set(resume_flat) - set(jd_flat))

            ats_score, sub_scores = compute_ats_score(
                resume_text, jd_text, resume_flat, jd_flat
            )

        st.markdown("---")
        st.markdown('<div class="section-header">📊 Analysis Results</div>', unsafe_allow_html=True)

        # ATS Score + sub-scores
        score_color = get_score_color(ats_score)
        score_label = get_score_label(ats_score)

        metric_cols = st.columns(5)
        sub_labels = list(sub_scores.keys())
        for i, col in enumerate(metric_cols):
            with col:
                key = sub_labels[i]
                val = sub_scores[key]
                col.metric(key, f"{val}%")

        st.markdown("<br>", unsafe_allow_html=True)

        # Main score + gauge
        left, right = st.columns([1, 1], gap="large")

        with left:
            st.markdown(f"""
            <div class="score-ring-wrap">
                <div>
                    <div class="score-number" style="color:{score_color}">{ats_score}</div>
                    <div class="score-label">ATS Score</div>
                </div>
                <div>
                    <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;margin-bottom:6px">{score_label}</div>
                    <div class="score-desc">
                        Your resume matches <strong style="color:{score_color}">{len(matched_skills)}</strong> of 
                        <strong>{len(jd_flat)}</strong> required skills. 
                        {'Great alignment!' if ats_score >= 65 else 'Consider adding missing skills.'}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Skill summary pills
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
            <div style="display:flex;gap:1rem;margin-top:0.5rem">
                <div class="card" style="flex:1;text-align:center;padding:1rem">
                    <div style="font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;color:#4ade80">{len(matched_skills)}</div>
                    <div style="font-family:'DM Mono',monospace;font-size:0.65rem;letter-spacing:0.12em;color:#4ade80;text-transform:uppercase">Matched</div>
                </div>
                <div class="card" style="flex:1;text-align:center;padding:1rem">
                    <div style="font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;color:#f7736a">{len(missing_skills)}</div>
                    <div style="font-family:'DM Mono',monospace;font-size:0.65rem;letter-spacing:0.12em;color:#f7736a;text-transform:uppercase">Missing</div>
                </div>
                <div class="card" style="flex:1;text-align:center;padding:1rem">
                    <div style="font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;color:#a89cf8">{len(bonus_skills)}</div>
                    <div style="font-family:'DM Mono',monospace;font-size:0.65rem;letter-spacing:0.12em;color:#a89cf8;text-transform:uppercase">Bonus</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with right:
            # Radar chart of sub-scores
            categories = list(sub_scores.keys())
            values = list(sub_scores.values())
            values.append(values[0])
            categories.append(categories[0])

            fig = go.Figure(go.Scatterpolar(
                r=values,
                theta=categories,
                fill='toself',
                fillcolor='rgba(124,106,247,0.15)',
                line=dict(color='#7c6af7', width=2),
                marker=dict(color='#7c6af7', size=6)
            ))
            fig.update_layout(
                polar=dict(
                    bgcolor='rgba(0,0,0,0)',
                    radialaxis=dict(visible=True, range=[0, 100],
                                   tickfont=dict(color='#6b6b8a', size=9),
                                   gridcolor='rgba(42,42,61,0.8)',
                                   linecolor='rgba(42,42,61,0.5)'),
                    angularaxis=dict(tickfont=dict(color='#e8e8f0', size=10),
                                    gridcolor='rgba(42,42,61,0.8)',
                                    linecolor='rgba(42,42,61,0.5)')
                ),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                showlegend=False,
                margin=dict(l=50, r=50, t=40, b=40),
                height=320
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Skills breakdown ──────────────────────────────────────────────────
        st.markdown("---")
        tab1, tab2, tab3 = st.tabs(["✅ Matched Skills", "⚠️ Missing Skills", "🌟 Bonus Skills"])

        with tab1:
            if matched_skills:
                # Group by category
                for cat, skills in resume_skills.items():
                    jd_cat_skills = jd_skills.get(cat, [])
                    both = [s for s in skills if s in jd_cat_skills]
                    if both:
                        st.markdown(f"**{cat}**")
                        pills = " ".join(f'<span class="pill pill-found">{s}</span>' for s in both)
                        st.markdown(f'<div class="pill-wrap">{pills}</div>', unsafe_allow_html=True)
                        st.markdown("")
            else:
                st.info("No direct skill matches found. Make sure skills are explicitly listed.")

        with tab2:
            if missing_skills:
                # Group missing by category
                for cat, jd_cat_skills in jd_skills.items():
                    res_cat_skills = resume_skills.get(cat, [])
                    miss = [s for s in jd_cat_skills if s not in res_cat_skills]
                    if miss:
                        st.markdown(f"**{cat}**")
                        pills = " ".join(f'<span class="pill pill-missing">{s}</span>' for s in miss)
                        st.markdown(f'<div class="pill-wrap">{pills}</div>', unsafe_allow_html=True)
                        st.markdown("")

                # Priority missing
                st.markdown("---")
                st.markdown("**🎯 Top Skills to Add (by JD frequency)**")
                norm_jd = normalize_text(jd_text)
                priority = sorted(missing_skills, key=lambda s: -norm_jd.count(s))[:10]
                pills = " ".join(f'<span class="pill pill-missing">{s}</span>' for s in priority)
                st.markdown(f'<div class="pill-wrap">{pills}</div>', unsafe_allow_html=True)
            else:
                st.success("🎉 No missing skills! Your resume covers all JD requirements.")

        with tab3:
            if bonus_skills:
                st.markdown("These skills in your resume exceed the JD requirements — great differentiators!")
                pills = " ".join(f'<span class="pill pill-neutral">{s}</span>' for s in sorted(bonus_skills))
                st.markdown(f'<div class="pill-wrap">{pills}</div>', unsafe_allow_html=True)
            else:
                st.info("No additional bonus skills detected.")

        # ── Skill coverage bar chart ──────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header">📈 Skill Category Coverage</div>', unsafe_allow_html=True)

        chart_data = []
        for cat in TECH_SKILLS:
            r = set(resume_skills.get(cat, []))
            j = set(jd_skills.get(cat, []))
            if j:
                coverage = len(r & j) / len(j) * 100
                chart_data.append({"Category": cat, "Coverage %": round(coverage, 1),
                                   "Matched": len(r & j), "Required": len(j)})

        if chart_data:
            df = pd.DataFrame(chart_data).sort_values("Coverage %", ascending=True)
            fig2 = go.Figure(go.Bar(
                x=df["Coverage %"],
                y=df["Category"],
                orientation='h',
                marker=dict(
                    color=df["Coverage %"],
                    colorscale=[[0, '#f7736a'], [0.5, '#facc15'], [1, '#4ade80']],
                    showscale=False
                ),
                text=[f"{v}%" for v in df["Coverage %"]],
                textposition='outside',
                textfont=dict(color='#e8e8f0', family='DM Mono', size=11)
            ))
            fig2.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(range=[0, 115], showgrid=False, showticklabels=False,
                           zeroline=False),
                yaxis=dict(tickfont=dict(color='#e8e8f0', size=11), gridcolor='rgba(42,42,61,0.5)'),
                margin=dict(l=10, r=60, t=10, b=10),
                height=max(250, len(chart_data) * 45)
            )
            st.plotly_chart(fig2, use_container_width=True)

        # ── Recommendations ───────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header">💡 Recommendations</div>', unsafe_allow_html=True)

        recs = []
        if ats_score < 50:
            recs.append(("🔴 Low ATS Score", "Your resume needs significant improvement. Focus on adding the missing skills and tailoring the content to match the job description closely."))
        if missing_skills:
            top_miss = ", ".join(f'`{s}`' for s in missing_skills[:5])
            recs.append(("⚡ Add Missing Skills", f"Prioritize adding: {top_miss}. Include these in your skills section and back them up with project experience."))
        if sub_scores["Structure"] < 60:
            recs.append(("📐 Improve Structure", "Add clearly labeled sections: Summary, Experience, Skills, Projects, Education. ATS parsers rely on these headers."))
        if sub_scores["Action Language"] < 60:
            recs.append(("✍️ Stronger Action Verbs", "Start bullet points with strong verbs like *Developed*, *Optimized*, *Architected*, *Led*, *Deployed*. Avoid passive language."))
        if sub_scores["Keyword Match"] < 50:
            recs.append(("🔍 Mirror JD Language", "Use the exact terminology from the job description — don't paraphrase. ATS systems match keywords literally."))
        if sub_scores["Content Richness"] < 60:
            recs.append(("📝 Expand Content", "Aim for 500–800 words. Add quantified achievements: *Reduced latency by 40%*, *Led a team of 5*, *Shipped 3 major features*."))
        if not recs:
            recs.append(("🎉 Looking Great!", "Your resume is well-optimized for this role. Consider fine-tuning your summary paragraph to directly mirror the job's core mission."))

        for title, body in recs:
            with st.expander(title):
                st.markdown(body)

        # ── Resume text preview ───────────────────────────────────────────────
        st.markdown("---")
        with st.expander("📄 Extracted Resume Text"):
            st.text_area("", resume_text[:3000] + ("…" if len(resume_text) > 3000 else ""),
                        height=300, disabled=True, label_visibility="collapsed")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:2.5rem 0 1rem;color:#3a3a5a;font-family:'DM Mono',monospace;font-size:0.7rem;letter-spacing:0.1em">
    RESUMEIQ · AI-POWERED RESUME ANALYZER · NLP + SKLEARN + STREAMLIT
</div>
""", unsafe_allow_html=True)
