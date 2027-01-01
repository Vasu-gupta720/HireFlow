"""Hybrid Natural Language Candidate Search (structured filters + FAISS semantic search)."""
import json
import re
from typing import Dict, List, Optional

from resume_parser import SKILL_DB, skill_pattern
from vector_search import search_candidates

CLOUD_SKILLS = {"aws", "azure", "gcp"}
MIN_YEARS_RE = re.compile(
    r"(?:at\s+least|min(?:imum)?|more\s+than|over|\b>=?\s*)(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
    re.IGNORECASE,
)
NEGATION_RE = re.compile(
    r"\b(?:lack(?:s|ing)?|without|no|missing)\s+([a-z0-9+#.\s/]+?)(?:\s+experience|\s+skills?|[,.;]|$)",
    re.IGNORECASE,
)


def parse_nl_filters(query: str) -> dict:
    """Extract deterministic structured constraints from a natural language query."""
    q_lower = (query or "").lower()
    required_skills: List[str] = []
    excluded_skills: List[str] = []

    # Negations (e.g. "lack cloud experience", "without aws")
    for neg_phrase in NEGATION_RE.findall(q_lower):
        if "cloud" in neg_phrase:
            excluded_skills.extend(CLOUD_SKILLS)
        for sk in SKILL_DB:
            if skill_pattern(sk).search(neg_phrase):
                excluded_skills.append(sk)

    excluded_set = set(excluded_skills)
    for sk in SKILL_DB:
        if sk in excluded_set:
            continue
        if skill_pattern(sk).search(q_lower):
            required_skills.append(sk)

    min_years = 0.0
    m = MIN_YEARS_RE.search(q_lower)
    if m:
        min_years = float(m.group(1))
    else:
        # Handle words like "two years"
        word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
        for word, val in word_map.items():
            if re.search(rf"(?:at\s+least|min(?:imum)?)\s+{word}\s+years?", q_lower):
                min_years = float(val)
                break

    wants_compare = bool(re.search(r"\bcompare\b", q_lower))

    return {
        "required_skills": sorted(set(required_skills)),
        "excluded_skills": sorted(excluded_set),
        "min_years": min_years,
        "wants_compare": wants_compare,
    }


def _candidate_skills(c: dict) -> set:
    val = c.get("skills")
    if isinstance(val, str):
        try:
            val = json.loads(val)
        except Exception:
            val = []
    return set(s.lower() for s in (val or []))


def hybrid_search(
    query: str,
    candidates: List[dict],
    k: int = 8,
    use_semantic: bool = True,
) -> Dict:
    """
    Combine structured constraint filtering with FAISS semantic ranking.
    Returns matched candidates with explicit filter_reasons and semantic similarity.
    """
    filters = parse_nl_filters(query)
    req_skills = filters["required_skills"]
    excl_skills = filters["excluded_skills"]
    min_years = filters["min_years"]

    # Map semantic similarity scores from FAISS (if available and requested)
    sem_map: Dict[int, float] = {}
    if use_semantic and candidates:
        try:
            sem_results = search_candidates(query, k=max(k, len(candidates)))
            for item in sem_results:
                sem_map[item["candidate"]["id"]] = float(item["similarity"])
        except Exception:
            pass

    results = []
    for c in candidates:
        c_skills = _candidate_skills(c)
        c_years = float(c.get("years_experience") or 0)
        reasons = []

        if min_years > 0 and c_years < min_years:
            continue
        if min_years > 0:
            reasons.append(f"{c_years} yrs exp ≥ {min_years} yrs")

        if any(ex in c_skills for ex in excl_skills):
            continue
        if excl_skills:
            reasons.append(f"Lacks {', '.join(excl_skills)}")

        if req_skills:
            matched_req = [sk for sk in req_skills if sk in c_skills]
            if not matched_req:
                continue
            missing_req = [sk for sk in req_skills if sk not in c_skills]
            if missing_req:
                # Prefer full matches, still allow partial when semantic search is active
                reasons.append(f"Matches {len(matched_req)}/{len(req_skills)} skills: {', '.join(matched_req)}")
            else:
                reasons.append(f"Matches all requested skills: {', '.join(matched_req)}")
            skill_ratio = len(matched_req) / len(req_skills)
        else:
            skill_ratio = 1.0

        sim = sem_map.get(c["id"], 0.0)
        if sim > 0:
            reasons.append(f"Semantic similarity: {sim}%")

        rank_score = round((skill_ratio * 60.0) + (sim * 0.4), 1)
        results.append({
            "candidate": c,
            "similarity": sim,
            "rank_score": rank_score,
            "matched_filters": reasons,
            "skill_match_ratio": round(skill_ratio * 100, 1),
        })

    results.sort(key=lambda x: (x["skill_match_ratio"], x["similarity"], x["rank_score"]), reverse=True)
    return {
        "query": query,
        "parsed_filters": filters,
        "results": results[: int(k)],
        "total_matched": len(results),
    }
