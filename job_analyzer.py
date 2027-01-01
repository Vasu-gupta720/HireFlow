"""Parses free-text job descriptions into structured, categorized requirements."""
import re
from typing import List

import ai_features
from resume_parser import SKILL_DB, skill_pattern
from schemas import JobRequirements

EXPERIENCE_RE = re.compile(
    r"(\d+)\+?\s*(?:-\s*\d+\s*)?years?", re.IGNORECASE
)
EXP_LINE_RE = re.compile(
    r"\b(\d+\+?\s*(?:-\s*\d+\s*)?years?|experience\s+(?:in|with|building|leading))\b",
    re.IGNORECASE,
)
EDU_RE = re.compile(
    r"\b(b\.?s\.?|b\.?tech|b\.?e\.?|bachelor|m\.?s\.?|m\.?tech|master|ph\.?d|degree|computer science|engineering)\b",
    re.IGNORECASE,
)
PREFERRED_MARKERS = [
    "preferred", "nice to have", "bonus", "good to have", "plus", "desired",
]
RESP_HEADERS = ("responsibilities", "what you will do", "what you'll do", "role overview", "duties")


def extract_required_skills(jd_text: str) -> List[str]:
    text_lower = jd_text.lower()
    found = set()
    for skill in SKILL_DB:
        if skill_pattern(skill).search(text_lower):
            found.add(skill)
    return sorted(found)


def extract_preferred_skills(jd_text: str) -> List[str]:
    """Skills mentioned near 'preferred'/'nice to have' markers."""
    text_lower = jd_text.lower()
    preferred = set()
    for marker in PREFERRED_MARKERS:
        idx = text_lower.find(marker)
        if idx != -1:
            window = text_lower[idx: idx + 450]
            for skill in SKILL_DB:
                if skill_pattern(skill).search(window):
                    preferred.add(skill)
    return sorted(preferred)


def extract_min_experience(jd_text: str) -> float:
    matches = EXPERIENCE_RE.findall(jd_text)
    years = [int(m) for m in matches if 0 < int(m) <= 30]
    return float(max(years)) if years else 0.0


def extract_experience_requirements(jd_text: str) -> List[str]:
    reqs = []
    for line in jd_text.splitlines():
        clean = line.strip("•-* \t")
        if 10 <= len(clean) <= 220 and EXP_LINE_RE.search(clean):
            reqs.append(clean)
    return reqs[:8]


def extract_educational_qualifications(jd_text: str) -> List[str]:
    edus = []
    for line in jd_text.splitlines():
        clean = line.strip("•-* \t")
        if 8 <= len(clean) <= 220 and EDU_RE.search(clean):
            edus.append(clean)
    return edus[:5]


def extract_responsibilities(jd_text: str) -> List[str]:
    lines = jd_text.splitlines()
    in_resp = False
    items = []
    for line in lines:
        stripped = line.strip()
        lower = stripped.lower().rstrip(":")
        if any(lower.startswith(h) for h in RESP_HEADERS):
            in_resp = True
            continue
        if in_resp:
            if stripped == "":
                if items:
                    break
                continue
            if len(stripped) <= 32 and stripped.endswith(":"):
                break
            clean = stripped.lstrip("•-*0123456789.) \t")
            if len(clean) >= 12:
                items.append(clean)
    return items[:10]


def parse_job_description(title: str, jd_text: str, use_ai: bool = False) -> dict:
    """
    Parse job description into categorized requirements.
    Deterministic regex parsing always runs as baseline/fallback.
    When use_ai=True and Gemini is available, enriches categories using schema validation.
    """
    required = extract_required_skills(jd_text)
    preferred = extract_preferred_skills(jd_text)
    required = [s for s in required if s not in preferred]
    min_exp = extract_min_experience(jd_text)
    exp_reqs = extract_experience_requirements(jd_text)
    edu_reqs = extract_educational_qualifications(jd_text)
    responsibilities = extract_responsibilities(jd_text)

    requirements = JobRequirements(
        title=title or "Untitled Role",
        mandatory_skills=required,
        preferred_skills=preferred,
        min_experience=min_exp,
        experience_requirements=exp_reqs,
        educational_qualifications=edu_reqs,
        responsibilities=responsibilities,
    )

    if use_ai and ai_features.is_available():
        prompt = f"""
Extract structured job requirements strictly from the job description below.
Do not invent requirements that are not written in the text.

Job Title: {title}
Job Description:
{ai_features.sanitize_untrusted_text(jd_text, 6000)}
"""
        ai_req, _, err = ai_features.generate_structured(prompt, JobRequirements)
        if ai_req and not err:
            # Merge with deterministic skills so known technical terms are never lost
            merged_mand = sorted(set([s.lower() for s in (ai_req.mandatory_skills or required)]))
            merged_pref = sorted(set([s.lower() for s in (ai_req.preferred_skills or preferred)]) - set(merged_mand))
            requirements = JobRequirements(
                title=title or ai_req.title or "Untitled Role",
                mandatory_skills=merged_mand,
                preferred_skills=merged_pref,
                min_experience=max(min_exp, float(ai_req.min_experience or 0)),
                experience_requirements=ai_req.experience_requirements or exp_reqs,
                educational_qualifications=ai_req.educational_qualifications or edu_reqs,
                responsibilities=ai_req.responsibilities or responsibilities,
            )

    req_dict = requirements.model_dump()
    return {
        "title": requirements.title,
        "raw_text": jd_text,
        "required_skills": requirements.mandatory_skills,
        "preferred_skills": requirements.preferred_skills,
        "min_experience": requirements.min_experience,
        "requirements_json": req_dict,
    }
