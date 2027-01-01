"""SQLite storage layer for candidates, jobs, matches, interviews, reports, and audit logs."""
import json
import os
import sqlite3
from datetime import datetime
from typing import List, Optional

DB_PATH = "resume_screener.db"
INDEX_FILES = (
    "candidate_index.faiss",
    "candidate_index_ids.pkl",
    "chunk_index.faiss",
    "chunk_index_meta.pkl",
)


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _add_column_if_missing(cur, table: str, column: str, definition: str):
    try:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
    except sqlite3.OperationalError:
        pass  # column already exists


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT,
            phone TEXT,
            skills TEXT,
            education TEXT,
            certifications TEXT,
            experience TEXT,
            projects TEXT,
            raw_text TEXT,
            years_experience REAL,
            filename TEXT,
            uploaded_at TEXT,
            embedding BLOB,
            content_hash TEXT,
            parsed_profile_json TEXT
        )
    """)

    # Non-breaking migrations for existing DBs
    _add_column_if_missing(cur, "candidates", "embedding", "BLOB")
    _add_column_if_missing(cur, "candidates", "content_hash", "TEXT")
    _add_column_if_missing(cur, "candidates", "parsed_profile_json", "TEXT")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            raw_text TEXT,
            required_skills TEXT,
            preferred_skills TEXT,
            min_experience REAL,
            created_at TEXT,
            requirements_json TEXT
        )
    """)
    _add_column_if_missing(cur, "jobs", "requirements_json", "TEXT")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS matches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER,
            job_id INTEGER,
            final_score REAL,
            skill_score REAL,
            semantic_score REAL,
            experience_score REAL,
            matched_skills TEXT,
            missing_skills TEXT,
            match_details_json TEXT,
            grouping TEXT,
            created_at TEXT,
            FOREIGN KEY(candidate_id) REFERENCES candidates(id),
            FOREIGN KEY(job_id) REFERENCES jobs(id)
        )
    """)
    _add_column_if_missing(cur, "matches", "match_details_json", "TEXT")
    _add_column_if_missing(cur, "matches", "grouping", "TEXT")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS ai_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER,
            job_id INTEGER,
            summary_json TEXT,
            model_version TEXT,
            created_at TEXT,
            UNIQUE(candidate_id, job_id),
            FOREIGN KEY(candidate_id) REFERENCES candidates(id),
            FOREIGN KEY(job_id) REFERENCES jobs(id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS interview_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER,
            job_id INTEGER,
            questions_json TEXT,
            followups_json TEXT,
            model_version TEXT,
            created_at TEXT,
            updated_at TEXT,
            FOREIGN KEY(candidate_id) REFERENCES candidates(id),
            FOREIGN KEY(job_id) REFERENCES jobs(id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS interview_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER,
            job_id INTEGER,
            raw_notes TEXT,
            analysis_json TEXT,
            model_version TEXT,
            created_at TEXT,
            FOREIGN KEY(candidate_id) REFERENCES candidates(id),
            FOREIGN KEY(job_id) REFERENCES jobs(id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS evaluation_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER,
            job_id INTEGER,
            report_json TEXT,
            is_edited INTEGER DEFAULT 0,
            model_version TEXT,
            created_at TEXT,
            updated_at TEXT,
            UNIQUE(candidate_id, job_id),
            FOREIGN KEY(candidate_id) REFERENCES candidates(id),
            FOREIGN KEY(job_id) REFERENCES jobs(id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER,
            job_id INTEGER,
            action TEXT,
            source_type TEXT,
            source_ref TEXT,
            extracted_info TEXT,
            ai_insight TEXT,
            related_requirement TEXT,
            model_version TEXT,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_candidate(data: dict) -> int:
    conn = get_connection()
    cur = conn.cursor()
    profile_json = data.get("parsed_profile_json")
    if isinstance(profile_json, dict):
        profile_json = json.dumps(profile_json)
    cur.execute("""
        INSERT INTO candidates (name, email, phone, skills, education,
            certifications, experience, projects, raw_text, years_experience,
            filename, uploaded_at, content_hash, parsed_profile_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data.get("name"), data.get("email"), data.get("phone"),
        json.dumps(data.get("skills", [])),
        json.dumps(data.get("education", [])),
        json.dumps(data.get("certifications", [])),
        json.dumps(data.get("experience", [])),
        json.dumps(data.get("projects", [])),
        data.get("raw_text", ""),
        data.get("years_experience", 0),
        data.get("filename", ""),
        datetime.now().isoformat(),
        data.get("content_hash"),
        profile_json,
    ))
    conn.commit()
    cid = cur.lastrowid
    conn.close()
    return cid


def get_candidate_by_id(candidate_id: int) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_candidate_by_hash(content_hash: str) -> Optional[dict]:
    if not content_hash:
        return None
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM candidates WHERE content_hash = ? LIMIT 1", (content_hash,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def save_job(data: dict) -> int:
    conn = get_connection()
    cur = conn.cursor()
    req_json = data.get("requirements_json")
    if isinstance(req_json, dict):
        req_json = json.dumps(req_json)
    cur.execute("""
        INSERT INTO jobs (title, raw_text, required_skills, preferred_skills,
            min_experience, created_at, requirements_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        data.get("title"), data.get("raw_text"),
        json.dumps(data.get("required_skills", [])),
        json.dumps(data.get("preferred_skills", [])),
        data.get("min_experience", 0),
        datetime.now().isoformat(),
        req_json,
    ))
    conn.commit()
    jid = cur.lastrowid
    conn.close()
    return jid


def get_job_by_id(job_id: int) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def save_match(data: dict) -> int:
    """Upsert match row for (candidate_id, job_id) to avoid duplicate stale scores."""
    conn = get_connection()
    cur = conn.cursor()
    details_json = data.get("match_details_json")
    if isinstance(details_json, dict):
        details_json = json.dumps(details_json)

    cur.execute(
        "DELETE FROM matches WHERE candidate_id = ? AND job_id = ?",
        (data["candidate_id"], data["job_id"]),
    )
    cur.execute("""
        INSERT INTO matches (candidate_id, job_id, final_score, skill_score,
            semantic_score, experience_score, matched_skills, missing_skills,
            match_details_json, grouping, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data["candidate_id"], data["job_id"], data["final_score"],
        data["skill_score"], data["semantic_score"], data["experience_score"],
        json.dumps(data["matched_skills"]), json.dumps(data["missing_skills"]),
        details_json,
        data.get("grouping"),
        datetime.now().isoformat(),
    ))
    conn.commit()
    mid = cur.lastrowid
    conn.close()
    return mid


def get_all_candidates() -> List[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM candidates").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_matches_for_job(job_id: int) -> List[dict]:
    conn = get_connection()
    rows = conn.execute("""
        SELECT m.*, c.name, c.email, c.filename
        FROM matches m JOIN candidates c ON m.candidate_id = c.id
        WHERE m.job_id = ?
        ORDER BY m.final_score DESC
    """, (job_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_jobs() -> List[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_ai_summary(candidate_id: int, job_id: int, summary: dict, model_version: str) -> int:
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.now().isoformat()
    cur.execute("""
        INSERT INTO ai_summaries (candidate_id, job_id, summary_json, model_version, created_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(candidate_id, job_id) DO UPDATE SET
            summary_json = excluded.summary_json,
            model_version = excluded.model_version,
            created_at = excluded.created_at
    """, (candidate_id, job_id, json.dumps(summary), model_version, now))
    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return rid


def get_ai_summary(candidate_id: int, job_id: int) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM ai_summaries WHERE candidate_id = ? AND job_id = ?",
        (candidate_id, job_id),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def save_interview_session(
    candidate_id: int,
    job_id: int,
    questions: list,
    followups: Optional[list] = None,
    model_version: str = "",
) -> int:
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.now().isoformat()
    cur.execute("""
        INSERT INTO interview_sessions
            (candidate_id, job_id, questions_json, followups_json, model_version, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        candidate_id, job_id,
        json.dumps(questions),
        json.dumps(followups or []),
        model_version,
        now, now,
    ))
    conn.commit()
    sid = cur.lastrowid
    conn.close()
    return sid


def update_interview_followups(session_id: int, followups: list):
    conn = get_connection()
    conn.execute(
        "UPDATE interview_sessions SET followups_json = ?, updated_at = ? WHERE id = ?",
        (json.dumps(followups), datetime.now().isoformat(), session_id),
    )
    conn.commit()
    conn.close()


def get_interview_sessions(candidate_id: int, job_id: Optional[int] = None) -> List[dict]:
    conn = get_connection()
    if job_id is not None:
        rows = conn.execute(
            "SELECT * FROM interview_sessions WHERE candidate_id = ? AND job_id = ? ORDER BY id DESC",
            (candidate_id, job_id),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM interview_sessions WHERE candidate_id = ? ORDER BY id DESC",
            (candidate_id,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_interview_note(
    candidate_id: int,
    job_id: int,
    raw_notes: str,
    analysis: dict,
    model_version: str = "",
) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO interview_notes (candidate_id, job_id, raw_notes, analysis_json, model_version, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (candidate_id, job_id, raw_notes, json.dumps(analysis), model_version, datetime.now().isoformat()))
    conn.commit()
    nid = cur.lastrowid
    conn.close()
    return nid


def get_interview_notes(candidate_id: int, job_id: Optional[int] = None) -> List[dict]:
    conn = get_connection()
    if job_id is not None:
        rows = conn.execute(
            "SELECT * FROM interview_notes WHERE candidate_id = ? AND job_id = ? ORDER BY id DESC",
            (candidate_id, job_id),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM interview_notes WHERE candidate_id = ? ORDER BY id DESC",
            (candidate_id,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_evaluation_report(
    candidate_id: int,
    job_id: int,
    report: dict,
    model_version: str = "",
    is_edited: bool = False,
) -> int:
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.now().isoformat()
    cur.execute("""
        INSERT INTO evaluation_reports
            (candidate_id, job_id, report_json, is_edited, model_version, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(candidate_id, job_id) DO UPDATE SET
            report_json = excluded.report_json,
            is_edited = excluded.is_edited,
            model_version = CASE WHEN excluded.model_version != '' THEN excluded.model_version ELSE evaluation_reports.model_version END,
            updated_at = excluded.updated_at
    """, (candidate_id, job_id, json.dumps(report), int(is_edited), model_version, now, now))
    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return rid


def get_evaluation_report(candidate_id: int, job_id: int) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM evaluation_reports WHERE candidate_id = ? AND job_id = ?",
        (candidate_id, job_id),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def log_audit_event(
    action: str,
    candidate_id: Optional[int] = None,
    job_id: Optional[int] = None,
    source_type: str = "",
    source_ref: str = "",
    extracted_info: str = "",
    ai_insight: str = "",
    related_requirement: str = "",
    model_version: str = "",
) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO audit_logs (
            candidate_id, job_id, action, source_type, source_ref,
            extracted_info, ai_insight, related_requirement, model_version, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        candidate_id, job_id, action, source_type, source_ref,
        extracted_info[:2000], ai_insight[:4000], related_requirement[:500],
        model_version, datetime.now().isoformat(),
    ))
    conn.commit()
    aid = cur.lastrowid
    conn.close()
    return aid


def get_audit_logs(
    candidate_id: Optional[int] = None,
    job_id: Optional[int] = None,
    action: Optional[str] = None,
    limit: int = 100,
) -> List[dict]:
    conn = get_connection()
    clauses, params = [], []
    if candidate_id is not None:
        clauses.append("candidate_id = ?")
        params.append(candidate_id)
    if job_id is not None:
        clauses.append("job_id = ?")
        params.append(job_id)
    if action:
        clauses.append("action = ?")
        params.append(action)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(int(limit), 500)))
    rows = conn.execute(
        f"SELECT * FROM audit_logs {where} ORDER BY id DESC LIMIT ?",
        tuple(params),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def clear_all():
    conn = get_connection()
    for t in (
        "audit_logs",
        "evaluation_reports",
        "interview_notes",
        "interview_sessions",
        "ai_summaries",
        "matches",
        "candidates",
        "jobs",
    ):
        conn.execute(f"DELETE FROM {t}")
    conn.commit()
    conn.close()

    # Clean up stale FAISS indexes so deleted candidates are never retrieved
    for fname in INDEX_FILES:
        if os.path.exists(fname):
            try:
                os.remove(fname)
            except OSError:
                pass
