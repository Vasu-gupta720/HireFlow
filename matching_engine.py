"""Scores candidates against a job with evidence-backed requirement checks and transparent grouping."""
import json
import re
from typing import Dict, List, Tuple

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from resume_parser import skill_pattern
from schemas import CandidateGroupLabel, RequirementEvidence, RequirementMatchResult

_model = None

WEIGHTS = {"skill": 0.5, "semantic": 0.3, "experience": 0.2}


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def _find_evidence_snippet(raw_text: str, keyword: str, max_len: int = 180) -> str:
    """Locate the first line in the resume containing keyword as traceable evidence."""
    if not raw_text or not keyword:
        return ""
    pat = skill_pattern(keyword)
    for line in raw_text.splitlines():
        clean = line.strip("•-* \t")
        if clean and pat.search(clean):
            return clean[:max_len]
    return ""


def _parse_json_list(val) -> List[str]:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def _parse_job_requirements(job: dict) -> dict:
    raw = job.get("requirements_json")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = {}
    if not isinstance(raw, dict):
        raw = {}
    return {
        "mandatory_skills": raw.get("mandatory_skills") or _parse_json_list(job.get("required_skills")),
        "preferred_skills": raw.get("preferred_skills") or _parse_json_list(job.get("preferred_skills")),
        "min_experience": float(raw.get("min_experience", job.get("min_experience") or 0)),
        "experience_requirements": raw.get("experience_requirements") or [],
        "educational_qualifications": raw.get("educational_qualifications") or [],
        "responsibilities": raw.get("responsibilities") or [],
    }


def skill_match_score(
    candidate_skills: list,
    required_skills: list,
    preferred_skills: list,
) -> tuple:
    cand_set = set(s.lower() for s in candidate_skills)
    req_set = set(s.lower() for s in required_skills)
    pref_set = set(s.lower() for s in preferred_skills)

    matched_required = cand_set & req_set
    matched_preferred = cand_set & pref_set
    missing_required = req_set - cand_set

    if not req_set and not pref_set:
        score = 50.0
    else:
        req_component = (len(matched_required) / len(req_set)) * 80 if req_set else 80
        pref_component = (len(matched_preferred) / len(pref_set)) * 20 if pref_set else 0
        score = req_component + pref_component

    return score, sorted(matched_required | matched_preferred), sorted(missing_required)


def semantic_similarity_score(resume_text: str, jd_text: str) -> float:
    model = get_model()
    embeddings = model.encode([resume_text[:5000], jd_text[:5000]])
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(max(0, min(100, sim * 100)))


def experience_score(candidate_years: float, min_required: float) -> float:
    if min_required <= 0:
        return 100.0
    if candidate_years >= min_required:
        return 100.0
    return max(0.0, (candidate_years / min_required) * 100)


def _classify_group(
    req_coverage: float,
    missing_mandatory: List[str],
    exp_score_val: float,
    unclear_count: int,
    candidate_years: float,
    min_exp: float,
) -> CandidateGroupLabel:
    """Transparent rule-based grouping (advisory only, never an automated decision)."""
    if req_coverage >= 0.8 and exp_score_val >= 80 and not missing_mandatory:
        return CandidateGroupLabel(
            group="Strong requirement alignment",
            rationale="Matches all mandatory skills with supporting experience evidence (advisory grouping).",
        )
    if missing_mandatory and (candidate_years >= min_exp and min_exp > 0):
        return CandidateGroupLabel(
            group="Relevant experience, missing mandatory skills",
            rationale=(
                f"Meets experience baseline ({candidate_years}y vs {min_exp}y) but lacks mandatory skill(s): "
                f"{', '.join(missing_mandatory[:4])}."
            ),
        )
    if req_coverage >= 0.45:
        return CandidateGroupLabel(
            group="Partial requirement alignment",
            rationale=(
                f"Matches {round(req_coverage * 100)}% of mandatory skills; "
                f"{len(missing_mandatory)} mandatory skill(s) need review or validation."
            ),
        )
    return CandidateGroupLabel(
        group="Requires further validation",
        rationale=(
            f"Limited explicit overlap ({round(req_coverage * 100)}% mandatory skills, "
            f"{unclear_count} unclear requirement(s)). Manual recruiter review recommended."
        ),
    )


def evaluate_requirements(candidate: dict, job: dict) -> RequirementMatchResult:
    """Build requirement-by-requirement evidence checks traceable to resume text."""
    raw_text = candidate.get("raw_text") or ""
    cand_skills = [s.lower() for s in _parse_json_list(candidate.get("skills"))]
    cand_skill_set = set(cand_skills)
    cand_edu = _parse_json_list(candidate.get("education"))
    cand_exp = _parse_json_list(candidate.get("experience"))
    cand_years = float(candidate.get("years_experience") or 0)

    reqs = _parse_job_requirements(job)
    mand_skills = [s.lower() for s in reqs["mandatory_skills"]]
    pref_skills = [s.lower() for s in reqs["preferred_skills"]]
    min_exp = reqs["min_experience"]

    checks: List[RequirementEvidence] = []
    matched_skills, missing_skills, weak_or_unclear = [], [], []

    for sk in mand_skills:
        snippet = _find_evidence_snippet(raw_text, sk)
        if sk in cand_skill_set:
            matched_skills.append(sk)
            # Check if skill appears in experience/projects beyond just a keyword list
            in_exp = any(skill_pattern(sk).search(e) for e in cand_exp)
            if in_exp:
                checks.append(RequirementEvidence(
                    requirement=sk, category="mandatory_skill", status="matched",
                    evidence=snippet or f"Listed in skills: {sk}",
                    explanation="Found in skills and referenced in experience section.",
                ))
            else:
                checks.append(RequirementEvidence(
                    requirement=sk, category="mandatory_skill", status="partial",
                    evidence=snippet or f"Listed in skills: {sk}",
                    explanation="Listed on resume, but not clearly detailed in experience bullets.",
                ))
                weak_or_unclear.append(f"{sk} (listed without project/work detail)")
        else:
            missing_skills.append(sk)
            checks.append(RequirementEvidence(
                requirement=sk, category="mandatory_skill", status="missing",
                evidence="",
                explanation="No mention found in extracted resume text.",
            ))

    for sk in pref_skills:
        snippet = _find_evidence_snippet(raw_text, sk)
        if sk in cand_skill_set:
            matched_skills.append(sk)
            checks.append(RequirementEvidence(
                requirement=sk, category="preferred_skill", status="matched",
                evidence=snippet or f"Listed in skills: {sk}",
                explanation="Preferred skill found on resume.",
            ))
        else:
            checks.append(RequirementEvidence(
                requirement=sk, category="preferred_skill", status="missing",
                evidence="",
                explanation="Optional/preferred skill not found.",
            ))

    # Experience check
    if min_exp > 0:
        if cand_years >= min_exp:
            exp_status = "matched"
            exp_expl = f"Estimated {cand_years} yrs meets {min_exp} yrs requirement."
        elif cand_years > 0:
            exp_status = "partial"
            exp_expl = f"Estimated {cand_years} yrs is below {min_exp} yrs requirement."
            weak_or_unclear.append(f"Experience ({cand_years}y estimated vs {min_exp}y required)")
        else:
            exp_status = "unclear"
            exp_expl = f"Could not determine exact years of experience from dates ({min_exp}y required)."
            weak_or_unclear.append("Years of experience could not be clearly parsed")
        checks.append(RequirementEvidence(
            requirement=f"Minimum {min_exp} years experience",
            category="experience",
            status=exp_status,
            evidence=cand_exp[0][:160] if cand_exp else "",
            explanation=exp_expl,
        ))

    # Education checks
    for edu_req in reqs["educational_qualifications"][:2]:
        edu_joined = " | ".join(cand_edu)
        if cand_edu and re.search(r"b\.?s|b\.?tech|b\.?e|bachelor|m\.?s|m\.?tech|master|ph\.?d|degree", edu_joined, re.I):
            checks.append(RequirementEvidence(
                requirement=edu_req, category="education", status="matched",
                evidence=cand_edu[0][:160],
                explanation="Relevant degree found in education section.",
            ))
        elif cand_edu:
            checks.append(RequirementEvidence(
                requirement=edu_req, category="education", status="unclear",
                evidence=cand_edu[0][:160],
                explanation="Education section found; degree equivalence requires manual check.",
            ))
            weak_or_unclear.append(f"Education requirement: {edu_req[:80]}")
        else:
            checks.append(RequirementEvidence(
                requirement=edu_req, category="education", status="unclear",
                evidence="",
                explanation="No education section extracted from resume.",
            ))
            weak_or_unclear.append("Education section missing or unreadable")

    # Additional strengths (skills not asked for in JD)
    jd_all_skills = set(mand_skills) | set(pref_skills)
    additional_strengths = sorted(cand_skill_set - jd_all_skills)[:10]

    # Relevant experience lines
    relevant_exp = [
        line[:180] for line in cand_exp
        if any(skill_pattern(sk).search(line) for sk in mand_skills + pref_skills)
    ][:5]

    req_coverage = (
        (len([s for s in mand_skills if s in cand_skill_set]) / len(mand_skills))
        if mand_skills else 1.0
    )
    exp_sc = experience_score(cand_years, min_exp)
    grouping = _classify_group(
        req_coverage=req_coverage,
        missing_mandatory=missing_skills,
        exp_score_val=exp_sc,
        unclear_count=len(weak_or_unclear),
        candidate_years=cand_years,
        min_exp=min_exp,
    )

    return RequirementMatchResult(
        requirement_checks=checks,
        matched_skills=sorted(set(matched_skills)),
        missing_skills=sorted(set(missing_skills)),
        relevant_experience=relevant_exp,
        weak_or_unclear_evidence=weak_or_unclear,
        additional_strengths=additional_strengths,
        grouping=grouping,
    )


def calculate_match(candidate: dict, job: dict) -> dict:
    cand_skills = _parse_json_list(candidate.get("skills"))
    reqs = _parse_job_requirements(job)
    req_skills = reqs["mandatory_skills"]
    pref_skills = reqs["preferred_skills"]

    skill_score, matched, missing = skill_match_score(cand_skills, req_skills, pref_skills)
    sem_score = semantic_similarity_score(candidate.get("raw_text", ""), job.get("raw_text", ""))
    exp_score = experience_score(float(candidate.get("years_experience") or 0), reqs["min_experience"])

    final_score = (
        skill_score * WEIGHTS["skill"]
        + sem_score * WEIGHTS["semantic"]
        + exp_score * WEIGHTS["experience"]
    )

    req_details = evaluate_requirements(candidate, job)

    return {
        "final_score": round(final_score, 1),
        "skill_score": round(skill_score, 1),
        "semantic_score": round(sem_score, 1),
        "experience_score": round(exp_score, 1),
        "matched_skills": matched,
        "missing_skills": missing,
        "grouping": req_details.grouping.group,
        "match_details": req_details.model_dump(),
    }


def rank_candidates(candidates: list, job: dict) -> list:
    results = []
    for c in candidates:
        m = calculate_match(c, job)
        m["candidate"] = c
        results.append(m)
    return sorted(results, key=lambda x: x["final_score"], reverse=True)
