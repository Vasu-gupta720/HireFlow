# HireFlow — AI-Powered Recruitment Intelligence Platform

> **Discover Talent. Understand Potential. Hire Smarter.**

HireFlow is an end-to-end AI recruitment intelligence platform that helps recruiters ingest PDF and DOCX resumes, analyze job descriptions, run explainable evidence-backed candidate matching, discover talent via natural-language semantic search, prepare and analyze interviews, generate editable evaluation reports, and chat with their candidate knowledge base through a grounded AI Copilot.

---

## Core Capabilities

### 1. Overview Command Center
- Live workspace KPIs: Total Candidates, Active Jobs, Candidates Evaluated, Strong Requirement Matches, Interviews Conducted, and Pending Reports.
- Interactive 6-step recruitment workflow tracking progress from resume upload to evaluation reports.
- Recent activity feed powered by persistent audit logs.

### 2. Resume & Job Description Intelligence
- Bulk **PDF & DOCX** resume upload (up to 10 MB per file) with empty/corrupted file handling and SHA-256 duplicate detection.
- Structured extraction of contact info, technical & soft skills, education, experience (with merged overlapping date ranges), projects, achievements, and certifications.
- Punctuation-safe skill matching (`C++`, `C#`, `.NET`, `Node.js`, `Next.js`, `CI/CD`).
- Categorized job description analysis: mandatory skills, preferred skills, minimum experience, experience requirements, educational qualifications, and responsibilities (deterministic parser with optional Gemini AI enhancement).

### 3. Explainable Candidate Matching & Talent Pool
- Weighted scoring model: **50% Skill Match + 30% Semantic Relevance + 20% Experience Alignment**.
- Requirement-by-requirement comparison with traceable resume evidence snippets, weak/unclear evidence flags, and additional strengths.
- Transparent advisory grouping (*Strong requirement alignment*, *Partial requirement alignment*, *Requires further validation*, *Relevant experience, missing mandatory skills*) — framed to support human review, never automated hiring decisions.
- Search, skill/experience/job/group filters, side-by-side comparison (radar chart + matrix), and CSV export.
- **Blind Recruitment Mode** to mask names, emails, and phone numbers across views.

### 4. Search & Discovery
- **Hybrid Natural Language Search**: combines structured constraints (skills, minimum years, negations like *"without cloud"*) with semantic vector search (`all-MiniLM-L6-v2` + FAISS).
- **Intelligent Candidate Grouping**: K-Means clustering with Silhouette score optimization to surface shared-skill talent pools.

### 5. Interview Intelligence Studio
- **Interview Preparation**: personalized questions across 6 categories (*technical, project, experience, problem-solving, behavioral, requirement validation*) with rationale, linked requirement, evaluation criteria, and resume evidence.
- **Interview Assistant**: analyzes a candidate's actual answer against the question to detect incomplete explanations, vague claims, or technical misunderstandings, then generates dynamic follow-up questions.
- **Interview Notes Analysis**: summarizes notes, separates demonstrated competencies from unverified claims, highlights concerns, and maps evidence to job requirements.
- **Evaluation Reports**: standardized 12-section report generator with inline recruiter editing, persistence, and Markdown export.

### 6. AI Recruiter Copilot (RAG)
- Grounded natural-language Q&A over uploaded candidate resumes using chunk-level FAISS retrieval and Google Gemini.
- Strictly cites source candidate excerpts used to generate each response.
- Automatic text-only Gemini model discovery (filters out audio, TTS, live, and embedding models).

### 7. Audit Trail & Security
- Persistent `audit_logs` table tracking candidate ID, job ID, source document/note, extracted info, AI insight, model version, and timestamp.
- Prompt-injection boundary sanitization (`<untrusted_data>`) on resumes, job text, and interview notes.
- Pydantic v2 schema validation with retry/backoff and JSON repair for structured AI outputs.
- Optional `RECRUITER_API_TOKEN` authentication guard for all `/api/*` endpoints.

---

## Architecture & Tech Stack

- **Backend API**: FastAPI + Uvicorn ([server.py](server.py))
- **Frontend**: Tailwind CSS, Chart.js, Lucide Icons ([static/index.html](static/index.html))
- **Legacy Dashboard**: Streamlit ([app.py](app.py))
- **Database**: SQLite (`resume_screener.db` via [database.py](database.py))
- **NLP & Parsing**: `pdfplumber`, `python-docx`, `spaCy` (`en_core_web_sm`)
- **Embeddings & Search**: `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`, `scikit-learn`
- **Generative AI**: Google Gemini (`google-generativeai`) with Pydantic validation (`schemas.py`)

```text
HireFlow/
├── server.py               # FastAPI server & REST API
├── static/index.html       # Main web UI (Overview, Talent Pool, Jobs, Interview, Copilot, Analytics)
├── app.py                  # Legacy Streamlit dashboard
├── database.py             # SQLite schema, migrations, and persistence helpers
├── schemas.py              # Pydantic v2 structured output models
├── resume_parser.py        # PDF/DOCX extraction, NER, skill & experience parsing
├── job_analyzer.py         # Categorized JD requirement parser
├── matching_engine.py      # Evidence-backed matching, scoring & advisory grouping
├── vector_search.py        # Candidate-level FAISS index & semantic search
├── nl_search.py            # Hybrid NL search (structured filters + FAISS)
├── clustering.py           # K-Means talent pool clustering
├── rag_assistant.py        # Chunk-level FAISS retrieval & grounded RAG chat
├── ai_features.py          # Gemini client, retries, prompt-injection guard & summaries
├── interview_service.py    # Questions, dynamic follow-ups, notes & evaluation reports
├── audit_service.py        # Audit trail logging & querying
├── requirements.txt        # Python dependencies
└── .streamlit/config.toml  # Dark theme config for legacy Streamlit UI
```

---

## Getting Started

### 1. Prerequisites
- Python 3.11 or 3.12
- A Google Gemini API key (for AI Copilot, structured summaries, and Interview Intelligence)

### 2. Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install "numpy<2" "scipy<1.14" "pyarrow<19"
.venv\Scripts\python.exe -m spacy download en_core_web_sm
```

> **Note:** `numpy<2`, `scipy<1.14`, and `pyarrow<19` keep binary compatibility with `spacy==3.7.5`, `faiss-cpu==1.8.0`, and `streamlit==1.38.0`.

### 3. Configure Environment Variables
Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional: enable Bearer / X-API-Key auth on all /api/* routes
# RECRUITER_API_TOKEN=your_secret_token
```

### 4. Run the Platform
```powershell
.venv\Scripts\uvicorn.exe server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

*(Optional legacy UI: `.venv\Scripts\streamlit.exe run app.py`)*

---

## API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/state` | Workspace state, deduplicated candidates, jobs, rankings, KPIs, and activity |
| `POST` | `/api/resumes/upload` | Bulk PDF/DOCX upload with validation & duplicate detection |
| `DELETE` | `/api/data` | Reset database and remove FAISS index files |
| `POST` | `/api/jobs` | Analyze and save a categorized job description (`use_ai` optional) |
| `POST` | `/api/rank` | Run explainable requirement matching & advisory grouping |
| `POST` | `/api/ai/summary` | Plain-text Gemini candidate summary |
| `POST` | `/api/ai/summary/structured` | Schema-validated structured AI summary |
| `GET` | `/api/ai/summary/{candidate_id}/{job_id}` | Fetch saved structured summary |
| `POST` | `/api/search` | Semantic candidate search (FAISS) |
| `POST` | `/api/search/hybrid` | Hybrid natural-language search (structured filters + FAISS) |
| `POST` | `/api/cluster` | K-Means talent pool clustering |
| `POST` | `/api/chat` | Grounded RAG recruiter copilot query |
| `POST` | `/api/chat/rebuild` | Rebuild RAG chunk index |
| `POST` | `/api/interview/questions` | Generate categorized personalized interview questions |
| `GET` | `/api/interview/sessions/{candidate_id}` | List saved interview sessions |
| `POST` | `/api/interview/followup` | Analyze candidate answer & generate dynamic follow-ups |
| `POST` | `/api/interview/notes` | Analyze and persist interview notes |
| `GET` | `/api/interview/notes/{candidate_id}` | List saved interview notes & analyses |
| `POST` | `/api/interview/report` | Generate standardized 12-section evaluation report |
| `GET` / `PUT` | `/api/interview/report/{candidate_id}/{job_id}` | Fetch or save recruiter-edited report |
| `GET` | `/api/interview/report/{candidate_id}/{job_id}/export` | Download report as Markdown |
| `GET` | `/api/audit` | Query AI audit trail & provenance logs |
| `GET` | `/api/export/{job_id}` | Export ranked candidates as CSV |

---

## License

Built for recruitment intelligence prototyping and hackathon demonstration.
