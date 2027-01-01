"""Centralized audit trail helpers for AI-generated insights and pipeline events."""
from typing import List, Optional
from database import get_audit_logs, log_audit_event


def record_audit(
    action: str,
    candidate_id: Optional[int] = None,
    job_id: Optional[int] = None,
    source_type: str = "",
    source_ref: str = "",
    extracted_info: str = "",
    ai_insight: str = "",
    related_requirement: str = "",
    model_version: str = "",
) -> Optional[int]:
    """Persist an audit entry safely without breaking the caller on logging errors."""
    try:
        return log_audit_event(
            action=action,
            candidate_id=candidate_id,
            job_id=job_id,
            source_type=source_type,
            source_ref=source_ref,
            extracted_info=extracted_info,
            ai_insight=ai_insight,
            related_requirement=related_requirement,
            model_version=model_version,
        )
    except Exception:
        return None


def list_audit_events(
    candidate_id: Optional[int] = None,
    job_id: Optional[int] = None,
    action: Optional[str] = None,
    limit: int = 100,
) -> List[dict]:
    return get_audit_logs(
        candidate_id=candidate_id,
        job_id=job_id,
        action=action,
        limit=limit,
    )
