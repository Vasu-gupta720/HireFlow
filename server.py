"""FastAPI server exposing HireFlow's AI Recruitment Intelligence Agent backend."""
import csv
import io
import json
import os
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import ai_features
from audit_service import list_audit_events, record_audit
from clustering import cluster_candidates, describe_cluster
from database import (
    clear_all,
    get_ai_summary,
    get_all_candidates,
    get_candidate_by_hash,
    get_candidate_by_id,
    get_evaluation_report,
    get_interview_notes,
    get_interview_sessions,
    get_job_by_id,
    get_jobs,
    get_matches_for_job,
    init_db,
    save_ai_summary,
    save_candidate,
    save_evaluation_report,
    save_interview_note,
    save_interview_session,
    save_job,
    save_match,
    update_interview_followups,
)
import interview_service
from job_analyzer import parse_job_description
from matching_engine import rank_candidates
from nl_search import hybrid_search
from rag_assistant import ask_recruiter_assistant, build_chunk_index
from resume_parser import compute_content_hash, parse_resume
from vector_search import build_index, search_candidates

init_db()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per resume
ALLOWED_EXTENSIONS = {"pdf", "docx"}

app = FastAPI(title="HireFlow AI Recruitment Intelligence API", version="3.0.0")
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def verify_auth(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    """Optional API token guard. Enabled automatically if RECRUITER_API_TOKEN is set in .env."""
    expected = os.environ.get("RECRUITER_API_TOKEN", "").strip()
    if not expected:
        return
    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != expected:
        raise HTTPException(status_code=401, detail="Unauthorized: invalid or missing API token.")


def _parse_json_field(val, default=None):
    if default is None:
        default = []
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except Exception:
            return default
    return default


def _serialize_candidate(c: dict) -> dict:
    return {
        "id": c["id"],
        "name": c.get("name") or "Unknown",
        "email": c.get("email") or "",
        "phone": c.get("phone") or "",
        "skills": _parse_json_field(c.get("skills"), []),
        "education": _parse_json_field(c.get("education"), []),
        "certifications": _parse_json_field(c.get("certifications"), []),
        "experience": _parse_json_field(c.get("experience"), []),
        "projects": _parse_json_field(c.get("projects"), []),
        "raw_text": c.get("raw_text") or "",
        "years_experience": c.get("years_experience") or 0,
        "filename": c.get("filename") or "",
        "uploaded_at": c.get("uploaded_at") or "",
        "content_hash": c.get("content_hash") or "",
        "parsed_profile": _parse_json_field(c.get("parsed_profile_json"), {}),
    }


def _serialize_job(j: dict) -> dict:
    return {
        "id": j["id"],
        "title": j.get("title") or "Untitled Role",
        "raw_text": j.get("raw_text") or "",
        "required_skills": _parse_json_field(j.get("required_skills"), []),
        "preferred_skills": _parse_json_field(j.get("preferred_skills"), []),
        "min_experience": j.get("min_experience") or 0,
        "requirements": _parse_json_field(j.get("requirements_json"), {}),
        "created_at": j.get("created_at") or "",
    }


def _serialize_match(m: dict, cand_map: dict) -> Optional[dict]:
    cid = m["candidate_id"]
    if cid not in cand_map:
        return None
    return {
        "candidate": cand_map[cid],
        "final_score": m["final_score"],
        "skill_score": m["skill_score"],
        "semantic_score": m["semantic_score"],
        "experience_score": m["experience_score"],
        "matched_skills": _parse_json_field(m.get("matched_skills"), []),
        "missing_skills": _parse_json_field(m.get("missing_skills"), []),
        "grouping": m.get("grouping") or "Requires further validation",
        "match_details": _parse_json_field(m.get("match_details_json"), {}),
    }


class JobCreateRequest(BaseModel):
    title: str = ""
    raw_text: str
    use_ai: bool = False


class RankRequest(BaseModel):
    job_id: int


class SearchRequest(BaseModel):
    query: str
    k: int = 5
    rebuild: bool = False


class HybridSearchRequest(BaseModel):
    query: str
    k: int = 8
    use_semantic: bool = True


class ClusterRequest(BaseModel):
    auto_k: bool = True
    n_clusters: Optional[int] = None


class ChatRequest(BaseModel):
    question: str
    k: int = 6


class AISummaryRequest(BaseModel):
    candidate_id: int
    job_id: int


class InterviewQuestionsRequest(BaseModel):
    candidate_id: int
    job_id: int
    count: int = 8


class FollowUpRequest(BaseModel):
    candidate_id: int
    job_id: int
    question: str
    answer: str
    related_requirement: str = ""
    session_id: Optional[int] = None


class InterviewNotesRequest(BaseModel):
    candidate_id: int
    job_id: int
    notes: str


class EvaluationReportRequest(BaseModel):
    candidate_id: int
    job_id: int
    interviewer_observations: str = ""


class EvaluationReportUpdateRequest(BaseModel):
    report: dict


@app.get("/")
def serve_home():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(str(index_path))


def _dedupe_candidates(candidates: List[dict]) -> List[dict]:
    """Hide identical duplicate candidate rows while preserving canonical earliest/latest record."""
    seen_hashes = set()
    seen_identities = set()
    deduped = []
    for c in candidates:
        ch = (c.get("content_hash") or "").strip()
        email = (c.get("email") or "").strip().lower()
        name = (c.get("name") or "").strip().lower()
        ident = (email, name) if email else None
        if ch and ch in seen_hashes:
            continue
        if ident and ident in seen_identities:
            continue
        if ch:
            seen_hashes.add(ch)
        if ident:
            seen_identities.add(ident)
        deduped.append(c)
    return deduped


@app.get("/api/state", dependencies=[Depends(verify_auth)])
def get_state(job_id: Optional[int] = None):
    raw_candidates = [_serialize_candidate(c) for c in get_all_candidates()]
    candidates = _dedupe_candidates(raw_candidates)
    jobs = [_serialize_job(j) for j in get_jobs()]
    rankings = []

    target_job_id = job_id if job_id is not None else (jobs[0]["id"] if jobs else None)
    if target_job_id is not None:
        raw_matches = get_matches_for_job(target_job_id)
        cand_map = {c["id"]: c for c in candidates}
        seen = set()
        for m in raw_matches:
            cid = m["candidate_id"]
            if cid in seen:
                continue
            item = _serialize_match(m, cand_map)
            if item:
                seen.add(cid)
                rankings.append(item)

    # Real interview & evaluation metrics from DB
    interviews_conducted = 0
    reports_count = 0
    for c in candidates:
        if get_interview_sessions(c["id"]):
            interviews_conducted += 1
        if target_job_id is not None and get_evaluation_report(c["id"], target_job_id):
            reports_count += 1

    recent_activity = list_audit_events(limit=12)
    audit_count = len(list_audit_events(limit=500))
    return {
        "candidates": candidates,
        "jobs": jobs,
        "rankings": rankings,
        "active_job_id": target_job_id,
        "ai_available": ai_features.is_available(),
        "audit_count": audit_count,
        "recent_activity": recent_activity,
        "metrics": {
            "total_candidates": len(candidates),
            "active_jobs": len(jobs),
            "candidates_evaluated": len(rankings),
            "strong_matches": len([r for r in rankings if r.get("final_score", 0) >= 70]),
            "interviews_conducted": interviews_conducted,
            "pending_evaluations": max(0, len(rankings) - reports_count),
            "reports_generated": reports_count,
        },
        "system_info": {
            "active_model": ai_features.get_active_model_name(),
            "auth_enabled": bool(os.environ.get("RECRUITER_API_TOKEN", "").strip()),
            "duplicate_rows_hidden": len(raw_candidates) - len(candidates),
        },
    }


@app.post("/api/resumes/upload", dependencies=[Depends(verify_auth)])
async def upload_resumes(files: List[UploadFile] = File(...)):
    parsed_results = []
    duplicates = []
    errors = []

    for f in files:
        fname = f.filename or "resume.pdf"
        ext = fname.lower().rsplit(".", 1)[-1] if "." in fname else ""
        if ext not in ALLOWED_EXTENSIONS:
            errors.append({"filename": fname, "error": f"Unsupported file type '.{ext}'. Use PDF or DOCX."})
            continue
        try:
            content = await f.read()
            if not content:
                errors.append({"filename": fname, "error": "File is empty."})
                continue
            if len(content) > MAX_UPLOAD_BYTES:
                errors.append({"filename": fname, "error": "File exceeds 10 MB size limit."})
                continue

            content_hash = compute_content_hash(content)
            existing = get_candidate_by_hash(content_hash)
            if existing:
                duplicates.append({"filename": fname, "existing_name": existing.get("name"), "existing_id": existing["id"]})
                continue

            parsed = parse_resume(io.BytesIO(content), filename=fname)
            cid = save_candidate(parsed)
            parsed["id"] = cid
            serialized = _serialize_candidate(parsed)
            parsed_results.append(serialized)
            record_audit(
                action="resume_uploaded",
                candidate_id=cid,
                source_type=ext,
                source_ref=fname,
                extracted_info=f"{len(serialized['skills'])} skills, {serialized['years_experience']} yrs exp",
                ai_insight="Parsed via pdfplumber/python-docx + spaCy NER",
                model_version="en_core_web_sm",
            )
        except Exception as e:
            errors.append({"filename": fname, "error": str(e)})

    return {"parsed": parsed_results, "duplicates": duplicates, "errors": errors}


@app.delete("/api/data", dependencies=[Depends(verify_auth)])
def clear_database():
    clear_all()
    return {"status": "cleared"}


@app.post("/api/jobs", dependencies=[Depends(verify_auth)])
def create_job(req: JobCreateRequest):
    if not req.raw_text.strip():
        raise HTTPException(status_code=400, detail="Job description text is required.")
    parsed_job = parse_job_description(req.title.strip() or "Untitled Role", req.raw_text, use_ai=req.use_ai)
    job_id = save_job(parsed_job)
    parsed_job["id"] = job_id
    serialized = _serialize_job(parsed_job)
    record_audit(
        action="job_analyzed",
        job_id=job_id,
        source_type="job_description",
        source_ref=serialized["title"],
        extracted_info=(
            f"{len(serialized['required_skills'])} mandatory skills, "
            f"{len(serialized['preferred_skills'])} preferred, {serialized['min_experience']}y min exp"
        ),
        ai_insight="Categorized via job_analyzer" + (" + Gemini" if req.use_ai else ""),
        model_version=ai_features.get_active_model_name() if req.use_ai else "deterministic",
    )
    return {"job_id": job_id, "job": serialized}


@app.post("/api/rank", dependencies=[Depends(verify_auth)])
def run_ranking(req: RankRequest):
    raw_job = get_job_by_id(req.job_id)
    if not raw_job:
        raise HTTPException(status_code=404, detail="Job not found.")
    selected_job = _serialize_job(raw_job)

    raw_candidates = get_all_candidates()
    if not raw_candidates:
        raise HTTPException(status_code=400, detail="No candidates uploaded yet.")

    cand_clean = [_serialize_candidate(c) for c in raw_candidates]
    results = rank_candidates(cand_clean, selected_job)
    for r in results:
        save_match({
            "candidate_id": r["candidate"]["id"],
            "job_id": selected_job["id"],
            "final_score": r["final_score"],
            "skill_score": r["skill_score"],
            "semantic_score": r["semantic_score"],
            "experience_score": r["experience_score"],
            "matched_skills": r["matched_skills"],
            "missing_skills": r["missing_skills"],
            "match_details_json": r.get("match_details", {}),
            "grouping": r.get("grouping", ""),
        })
        record_audit(
            action="candidate_matched",
            candidate_id=r["candidate"]["id"],
            job_id=selected_job["id"],
            source_type="matching_engine",
            source_ref=r["candidate"].get("filename", ""),
            extracted_info=(
                f"Matched: {len(r['matched_skills'])}, Missing: {len(r['missing_skills'])}, "
                f"Group: {r.get('grouping', '')}"
            ),
            ai_insight=f"Score {r['final_score']}% (Skill {r['skill_score']}%, Semantic {r['semantic_score']}%, Exp {r['experience_score']}%)",
            related_requirement=selected_job["title"],
            model_version="all-MiniLM-L6-v2",
        )
    return {"job": selected_job, "rankings": results}


def _load_candidate_job_and_match(candidate_id: int, job_id: int):
    raw_c = get_candidate_by_id(candidate_id)
    if not raw_c:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    raw_j = get_job_by_id(job_id)
    if not raw_j:
        raise HTTPException(status_code=404, detail="Job not found.")
    cand = _serialize_candidate(raw_c)
    job = _serialize_job(raw_j)
    matches = get_matches_for_job(job_id)
    match_row = next((m for m in matches if m["candidate_id"] == candidate_id), None)
    if match_row:
        match = _serialize_match(match_row, {candidate_id: cand})
    else:
        computed = rank_candidates([cand], job)[0]
        match = computed
    return cand, job, match


@app.post("/api/ai/summary", dependencies=[Depends(verify_auth)])
def generate_ai_summary(req: AISummaryRequest):
    if not ai_features.is_available():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set.")
    cand, job, match = _load_candidate_job_and_match(req.candidate_id, req.job_id)
    summary = ai_features.summarize_candidate(cand, match)
    return {"summary": summary}


@app.post("/api/ai/summary/structured", dependencies=[Depends(verify_auth)])
def generate_structured_ai_summary(req: AISummaryRequest):
    if not ai_features.is_available():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set.")
    cand, job, match = _load_candidate_job_and_match(req.candidate_id, req.job_id)
    summary, model_used, err = ai_features.generate_structured_summary(cand, job, match)
    if err or not summary:
        raise HTTPException(status_code=500, detail=err or "Failed to generate structured summary.")
    save_ai_summary(req.candidate_id, req.job_id, summary, model_used)
    return {"summary": summary, "model_version": model_used}


@app.get("/api/ai/summary/{candidate_id}/{job_id}", dependencies=[Depends(verify_auth)])
def get_saved_structured_summary(candidate_id: int, job_id: int):
    row = get_ai_summary(candidate_id, job_id)
    if not row:
        return {"summary": None}
    return {
        "summary": _parse_json_field(row.get("summary_json"), None),
        "model_version": row.get("model_version", ""),
        "created_at": row.get("created_at", ""),
    }


@app.post("/api/interview/questions", dependencies=[Depends(verify_auth)])
def api_generate_questions(req: InterviewQuestionsRequest):
    if not ai_features.is_available():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set.")
    cand, job, match = _load_candidate_job_and_match(req.candidate_id, req.job_id)
    data, model_used, err = interview_service.generate_personalized_questions(cand, job, match, count=req.count)
    if err or not data:
        raise HTTPException(status_code=500, detail=err or "Failed to generate questions.")
    sid = save_interview_session(req.candidate_id, req.job_id, data.get("questions", []), [], model_used)
    return {"session_id": sid, "questions": data.get("questions", []), "model_version": model_used}


@app.get("/api/interview/sessions/{candidate_id}", dependencies=[Depends(verify_auth)])
def api_list_interview_sessions(candidate_id: int, job_id: Optional[int] = None):
    rows = get_interview_sessions(candidate_id, job_id)
    return {
        "sessions": [
            {
                "id": r["id"],
                "candidate_id": r["candidate_id"],
                "job_id": r["job_id"],
                "questions": _parse_json_field(r.get("questions_json"), []),
                "followups": _parse_json_field(r.get("followups_json"), []),
                "model_version": r.get("model_version", ""),
                "created_at": r.get("created_at", ""),
            }
            for r in rows
        ]
    }


@app.post("/api/interview/followup", dependencies=[Depends(verify_auth)])
def api_generate_followup(req: FollowUpRequest):
    if not ai_features.is_available():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set.")
    if not req.question.strip() or not req.answer.strip():
        raise HTTPException(status_code=400, detail="Both question and candidate answer are required.")
    cand, job, _ = _load_candidate_job_and_match(req.candidate_id, req.job_id)
    analysis, model_used, err = interview_service.analyze_answer_and_followup(
        cand, job, req.question, req.answer, req.related_requirement
    )
    if err or not analysis:
        raise HTTPException(status_code=500, detail=err or "Failed to generate follow-up analysis.")

    if req.session_id:
        sessions = get_interview_sessions(req.candidate_id, req.job_id)
        sess = next((s for s in sessions if s["id"] == req.session_id), None)
        if sess:
            fups = _parse_json_field(sess.get("followups_json"), [])
            fups.append({"question": req.question, "answer": req.answer, "analysis": analysis})
            update_interview_followups(req.session_id, fups)

    return {"analysis": analysis, "model_version": model_used}


@app.post("/api/interview/notes", dependencies=[Depends(verify_auth)])
def api_analyze_notes(req: InterviewNotesRequest):
    if not ai_features.is_available():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set.")
    if not req.notes.strip():
        raise HTTPException(status_code=400, detail="Interview notes cannot be empty.")
    cand, job, _ = _load_candidate_job_and_match(req.candidate_id, req.job_id)
    analysis, model_used, err = interview_service.analyze_interview_notes(cand, job, req.notes)
    if err or not analysis:
        raise HTTPException(status_code=500, detail=err or "Failed to analyze interview notes.")
    nid = save_interview_note(req.candidate_id, req.job_id, req.notes, analysis, model_used)
    return {"note_id": nid, "analysis": analysis, "model_version": model_used}


@app.get("/api/interview/notes/{candidate_id}", dependencies=[Depends(verify_auth)])
def api_list_notes(candidate_id: int, job_id: Optional[int] = None):
    rows = get_interview_notes(candidate_id, job_id)
    return {
        "notes": [
            {
                "id": r["id"],
                "candidate_id": r["candidate_id"],
                "job_id": r["job_id"],
                "raw_notes": r.get("raw_notes", ""),
                "analysis": _parse_json_field(r.get("analysis_json"), {}),
                "model_version": r.get("model_version", ""),
                "created_at": r.get("created_at", ""),
            }
            for r in rows
        ]
    }


@app.post("/api/interview/report", dependencies=[Depends(verify_auth)])
def api_generate_report(req: EvaluationReportRequest):
    if not ai_features.is_available():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set.")
    cand, job, match = _load_candidate_job_and_match(req.candidate_id, req.job_id)
    notes_rows = get_interview_notes(req.candidate_id, req.job_id)
    notes_analyses = [_parse_json_field(r.get("analysis_json"), {}) for r in notes_rows]

    report, model_used, err = interview_service.generate_evaluation_report(
        cand, job, match, notes_analyses, req.interviewer_observations
    )
    if err or not report:
        raise HTTPException(status_code=500, detail=err or "Failed to generate evaluation report.")
    save_evaluation_report(req.candidate_id, req.job_id, report, model_used, is_edited=False)
    return {"report": report, "model_version": model_used, "is_edited": False}


@app.get("/api/interview/report/{candidate_id}/{job_id}", dependencies=[Depends(verify_auth)])
def api_get_report(candidate_id: int, job_id: int):
    row = get_evaluation_report(candidate_id, job_id)
    if not row:
        return {"report": None}
    return {
        "report": _parse_json_field(row.get("report_json"), None),
        "is_edited": bool(row.get("is_edited")),
        "model_version": row.get("model_version", ""),
        "updated_at": row.get("updated_at", ""),
    }


@app.put("/api/interview/report/{candidate_id}/{job_id}", dependencies=[Depends(verify_auth)])
def api_update_report(candidate_id: int, job_id: int, req: EvaluationReportUpdateRequest):
    save_evaluation_report(candidate_id, job_id, req.report, is_edited=True)
    record_audit(
        action="evaluation_report_edited",
        candidate_id=candidate_id,
        job_id=job_id,
        source_type="recruiter_edit",
        source_ref="evaluation_report",
        ai_insight=str(req.report.get("overall_requirement_alignment", ""))[:500],
        model_version="human_edited",
    )
    return {"status": "saved", "is_edited": True}


@app.get("/api/interview/report/{candidate_id}/{job_id}/export", dependencies=[Depends(verify_auth)])
def api_export_report_md(candidate_id: int, job_id: int):
    row = get_evaluation_report(candidate_id, job_id)
    if not row:
        raise HTTPException(status_code=404, detail="Evaluation report not found.")
    rep = _parse_json_field(row.get("report_json"), {})
    cand_name = rep.get("candidate_info", {}).get("name", f"Candidate {candidate_id}")
    job_title = rep.get("job_role_info", {}).get("title", f"Job {job_id}")

    def bullets(items):
        return "\n".join(f"- {i}" for i in (items or [])) or "- None"

    md = f"""# Interview Evaluation Report — {cand_name}
**Target Role:** {job_title}  
**Edited by Recruiter:** {"Yes" if row.get("is_edited") else "No"}  
**Updated:** {row.get("updated_at", "")}

## Interview Summary
{rep.get("interview_summary", "")}

## Technical Evaluation
{rep.get("technical_evaluation", "")}

## Project Understanding
{rep.get("project_understanding", "")}

## Problem-Solving Assessment
{rep.get("problem_solving_assessment", "")}

## Communication Assessment
{rep.get("communication_assessment", "")}

## Supporting Evidence
{bullets(rep.get("supporting_evidence"))}

## Unanswered Evaluation Areas
{bullets(rep.get("unanswered_evaluation_areas"))}

## Areas Requiring Further Validation
{bullets(rep.get("areas_requiring_validation"))}

## Interviewer Observations
{rep.get("interviewer_observations", "")}

## Overall Requirement Alignment
{rep.get("overall_requirement_alignment", "")}
"""
    return Response(
        content=md,
        media_type="text/markdown",
        headers={"Content-Disposition": f"attachment; filename=evaluation_report_{candidate_id}_{job_id}.md"},
    )


@app.post("/api/search", dependencies=[Depends(verify_auth)])
def semantic_search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Please enter a search query.")
    if not get_all_candidates():
        raise HTTPException(status_code=400, detail="Upload resumes first before searching.")
    try:
        if req.rebuild:
            build_index()
        results = search_candidates(req.query, k=int(req.k))
        clean = [
            {"candidate": _serialize_candidate(r["candidate"]), "similarity": r["similarity"]}
            for r in results
        ]
        return {"results": clean}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/search/hybrid", dependencies=[Depends(verify_auth)])
def api_hybrid_search(req: HybridSearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    candidates = [_serialize_candidate(c) for c in get_all_candidates()]
    if not candidates:
        raise HTTPException(status_code=400, detail="Upload resumes first before searching.")
    return hybrid_search(req.query, candidates, k=req.k, use_semantic=req.use_semantic)


@app.post("/api/cluster", dependencies=[Depends(verify_auth)])
def run_clustering(req: ClusterRequest):
    candidates = get_all_candidates()
    if len(candidates) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 candidates to run clustering.")
    try:
        n_clusters = None if req.auto_k else req.n_clusters
        result = cluster_candidates(candidates, n_clusters=n_clusters)
        formatted = []
        for cid, members in sorted(result["clusters"].items()):
            summary = describe_cluster(members)
            formatted.append({
                "cluster_id": cid + 1,
                "size": summary["size"],
                "avg_experience": summary["avg_experience"],
                "top_skills": summary["top_skills"],
                "members": [_serialize_candidate(m) for m in members],
            })
        return {
            "n_clusters": result["n_clusters"],
            "silhouette_score": result["silhouette_score"],
            "clusters": formatted,
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat", dependencies=[Depends(verify_auth)])
def recruiter_chat(req: ChatRequest):
    if not ai_features.is_available():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not set.")
    if not get_all_candidates():
        raise HTTPException(status_code=400, detail="Upload resumes first.")
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    result = ask_recruiter_assistant(req.question, k=req.k)
    return result


@app.post("/api/chat/rebuild", dependencies=[Depends(verify_auth)])
def rebuild_chat_index():
    candidates = get_all_candidates()
    if not candidates:
        raise HTTPException(status_code=400, detail="Upload resumes first.")
    build_chunk_index(candidates)
    return {"status": "rebuilt", "candidates": len(candidates)}


@app.get("/api/audit", dependencies=[Depends(verify_auth)])
def api_get_audit(
    candidate_id: Optional[int] = None,
    job_id: Optional[int] = None,
    action: Optional[str] = None,
    limit: int = 100,
):
    return {"logs": list_audit_events(candidate_id=candidate_id, job_id=job_id, action=action, limit=limit)}


@app.get("/api/export/{job_id}", dependencies=[Depends(verify_auth)])
def export_csv(job_id: int):
    matches = get_matches_for_job(job_id)
    if not matches:
        raise HTTPException(status_code=404, detail="No ranked results found for this job.")

    seen = set()
    rows = []
    for m in matches:
        cid = m["candidate_id"]
        if cid in seen:
            continue
        seen.add(cid)
        rows.append(m)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Rank", "Name", "Email", "Group", "Final Score", "Skill Score",
        "Semantic Score", "Experience Score", "Matched Skills", "Missing Skills"
    ])
    for i, r in enumerate(rows):
        matched = ", ".join(_parse_json_field(r.get("matched_skills"), []))
        missing = ", ".join(_parse_json_field(r.get("missing_skills"), []))
        writer.writerow([
            i + 1, r["name"], r["email"], r.get("grouping", ""), r["final_score"], r["skill_score"],
            r["semantic_score"], r["experience_score"], matched, missing
        ])

    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=candidate_rankings_job_{job_id}.csv"},
    )
