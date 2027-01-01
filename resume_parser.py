"""Extracts text and structured candidate info from PDF and DOCX resumes."""
import hashlib
import io
import re
from datetime import datetime
from typing import List, Tuple

import pdfplumber
import spacy

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

nlp = spacy.load("en_core_web_sm")

SOFT_SKILLS = {
    "communication", "leadership", "teamwork", "problem solving",
    "project management", "agile", "scrum", "collaboration",
    "mentoring", "time management", "critical thinking",
}

SKILL_DB = [
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "r",
    "html", "css", "php", "go", "rust", "matlab", "scala",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "reinforcement learning", "tensorflow", "pytorch",
    "keras", "scikit-learn", "sklearn", "pandas", "numpy", "opencv",
    "huggingface", "transformers", "langchain", "llamaindex", "spacy",
    "nltk", "yolo", "easyocr", "gradient boosting", "xgboost", "lightgbm",
    "rag", "llm", "generative ai",
    "django", "flask", "fastapi", "streamlit", "react", "node.js", "next.js",
    "angular", "vue", "spring boot", ".net", "graphql", "rest api",
    "mysql", "postgresql", "mongodb", "firebase", "supabase", "sqlite",
    "redis", "chromadb", "faiss", "pinecone",
    "aws", "azure", "gcp", "docker", "kubernetes", "git", "github", "linux",
    "ci/cd", "jenkins", "terraform",
    "power bi", "tableau", "excel", "data analysis", "data visualization",
    "statistics", "a/b testing",
    "communication", "leadership", "teamwork", "problem solving",
    "project management", "agile", "scrum", "collaboration", "mentoring",
]

SECTION_HEADERS = {
    "experience": ["experience", "work experience", "employment history",
                   "professional experience"],
    "education": ["education", "academic background", "qualifications"],
    "skills": ["skills", "technical skills", "core competencies", "technologies"],
    "projects": ["projects", "personal projects", "academic projects"],
    "certifications": ["certifications", "certificates", "licenses"],
    "achievements": ["achievements", "awards", "honors", "accomplishments"],
}

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(\+?\d[\d\-\s()]{8,14}\d)")
DATE_RANGE_RE = re.compile(
    r"(\d{4})\s*(?:-|to|–|—)\s*(present|current|\d{4})", re.IGNORECASE
)
MAX_RESUME_TEXT_CHARS = 100_000


def skill_pattern(skill: str) -> re.Pattern:
    """Build a boundary regex that handles punctuation skills (c++, c#, .net, ci/cd, node.js)."""
    return re.compile(r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])", re.IGNORECASE)


def compute_content_hash(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def extract_text_from_pdf(file) -> str:
    """file: a file-like object (BytesIO, UploadedFile, etc.)."""
    text_parts = []
    try:
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
    except Exception as e:
        raise ValueError(f"Unreadable or corrupted PDF file: {e}") from e
    return "\n".join(text_parts)


def extract_text_from_docx(file) -> str:
    """Extract paragraph and table text from a DOCX file-like object."""
    if DocxDocument is None:
        raise ValueError("python-docx is not installed. Run: pip install python-docx")
    try:
        doc = DocxDocument(file)
    except Exception as e:
        raise ValueError(f"Unreadable or corrupted DOCX file: {e}") from e

    parts = []
    for p in doc.paragraphs:
        if p.text and p.text.strip():
            parts.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def extract_text_from_file(file, filename: str = "") -> str:
    ext = (filename or "").lower().rsplit(".", 1)[-1] if "." in (filename or "") else "pdf"
    if ext == "docx":
        text = extract_text_from_docx(file)
    elif ext == "pdf":
        text = extract_text_from_pdf(file)
    else:
        raise ValueError(f"Unsupported file format '.{ext}'. Only PDF and DOCX are supported.")

    text = (text or "").strip()
    if not text:
        raise ValueError("No readable text found in document (it may be scanned or empty).")
    return text[:MAX_RESUME_TEXT_CHARS]


def _split_into_sections(text: str) -> dict:
    lines = text.split("\n")
    sections = {"header": []}
    current = "header"

    for line in lines:
        stripped = line.strip().lower().rstrip(":")
        matched_section = None
        for key, headers in SECTION_HEADERS.items():
            if any(stripped == h or stripped.startswith(h + " ") for h in headers):
                if len(stripped) <= 45:
                    matched_section = key
                    break
        if matched_section:
            current = matched_section
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return sections


def extract_name(text: str) -> str:
    first_lines = "\n".join([l for l in text.split("\n") if l.strip()][:5])
    doc = nlp(first_lines)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text.strip()
    for line in text.split("\n"):
        line = line.strip()
        if 2 <= len(line.split()) <= 4 and not EMAIL_RE.search(line) and not re.search(r"\d{4}", line):
            return line
    return "Unknown"


def extract_email(text: str) -> str:
    match = EMAIL_RE.search(text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    match = PHONE_RE.search(text)
    return match.group(0).strip() if match else ""


def extract_skills(text: str) -> List[str]:
    text_lower = text.lower()
    found = set()
    for skill in SKILL_DB:
        if skill_pattern(skill).search(text_lower):
            found.add(skill)
    return sorted(found)


def split_skills(skills: List[str]) -> Tuple[List[str], List[str]]:
    tech = [s for s in skills if s.lower() not in SOFT_SKILLS]
    soft = [s for s in skills if s.lower() in SOFT_SKILLS]
    return tech, soft


def estimate_years_experience(text: str) -> float:
    """Merge overlapping date ranges and compute total experience using current year."""
    current_year = datetime.now().year
    ranges = DATE_RANGE_RE.findall(text)
    intervals = []
    for start, end in ranges:
        start_year = int(start)
        if start_year < 1970 or start_year > current_year:
            continue
        end_year = current_year if end.lower() in ("present", "current") else int(end)
        if end_year > current_year:
            end_year = current_year
        if end_year >= start_year:
            intervals.append((start_year, end_year))

    if not intervals:
        return 0.0

    # Merge overlapping intervals so concurrent roles/projects aren't double-counted
    intervals.sort()
    merged = [intervals[0]]
    for start_y, end_y in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start_y <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end_y))
        else:
            merged.append((start_y, end_y))

    total_years = sum(end_y - start_y for start_y, end_y in merged)
    return float(max(0, min(total_years, 50)))


def _clean_section(lines: list) -> list:
    return [l.strip("•- \t") for l in lines if l.strip()]


def parse_resume(file, filename: str = "") -> dict:
    """Parse PDF or DOCX resume from a file-like object."""
    raw_bytes = None
    if hasattr(file, "read"):
        raw_bytes = file.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")
        stream = io.BytesIO(raw_bytes)
    else:
        with open(file, "rb") as fh:
            raw_bytes = fh.read()
        stream = io.BytesIO(raw_bytes)

    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    content_hash = compute_content_hash(raw_bytes)
    text = extract_text_from_file(stream, filename=filename)
    sections = _split_into_sections(text)
    skills = extract_skills(text)
    technical_skills, soft_skills = split_skills(skills)

    profile = {
        "name": extract_name(text),
        "email": extract_email(text),
        "phone": extract_phone(text),
        "technical_skills": technical_skills,
        "soft_skills": soft_skills,
        "technologies": technical_skills,
        "education": _clean_section(sections.get("education", [])),
        "certifications": _clean_section(sections.get("certifications", [])),
        "experience": _clean_section(sections.get("experience", [])),
        "projects": _clean_section(sections.get("projects", [])),
        "achievements": _clean_section(sections.get("achievements", [])),
        "years_experience": estimate_years_experience(text),
    }

    return {
        "filename": filename,
        "content_hash": content_hash,
        "name": profile["name"],
        "email": profile["email"],
        "phone": profile["phone"],
        "skills": skills,
        "education": profile["education"],
        "certifications": profile["certifications"],
        "experience": profile["experience"],
        "projects": profile["projects"],
        "years_experience": profile["years_experience"],
        "raw_text": text,
        "parsed_profile_json": profile,
    }
