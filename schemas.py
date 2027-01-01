"""Pydantic schemas for structured AI outputs, matching, interviews, and auditing."""
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class CandidateProfile(BaseModel):
    name: str = "Unknown"
    email: str = ""
    phone: str = ""
    technical_skills: List[str] = Field(default_factory=list)
    soft_skills: List[str] = Field(default_factory=list)
    technologies: List[str] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)
    experience: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    years_experience: float = 0.0
    summary_notes: str = ""


class JobRequirements(BaseModel):
    title: str = "Untitled Role"
    mandatory_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    min_experience: float = 0.0
    experience_requirements: List[str] = Field(default_factory=list)
    educational_qualifications: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)


RequirementStatus = Literal["matched", "partial", "missing", "unclear"]


class RequirementEvidence(BaseModel):
    requirement: str
    category: Literal["mandatory_skill", "preferred_skill", "experience", "education", "responsibility"]
    status: RequirementStatus
    evidence: str = ""
    explanation: str = ""


class CandidateGroupLabel(BaseModel):
    group: Literal[
        "Strong requirement alignment",
        "Partial requirement alignment",
        "Requires further validation",
        "Relevant experience, missing mandatory skills",
    ]
    rationale: str


class RequirementMatchResult(BaseModel):
    requirement_checks: List[RequirementEvidence] = Field(default_factory=list)
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    relevant_experience: List[str] = Field(default_factory=list)
    weak_or_unclear_evidence: List[str] = Field(default_factory=list)
    additional_strengths: List[str] = Field(default_factory=list)
    grouping: CandidateGroupLabel


class CandidateSummary(BaseModel):
    candidate_overview: str
    relevant_technical_skills: List[str] = Field(default_factory=list)
    professional_experience: List[str] = Field(default_factory=list)
    relevant_projects: List[str] = Field(default_factory=list)
    educational_background: List[str] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    missing_or_unclear_info: List[str] = Field(default_factory=list)
    job_matching_evidence: List[str] = Field(default_factory=list)
    suggested_interview_validation_areas: List[str] = Field(default_factory=list)


QuestionCategory = Literal[
    "technical",
    "project",
    "experience",
    "problem_solving",
    "behavioral",
    "requirement_validation",
]


class InterviewQuestion(BaseModel):
    category: QuestionCategory
    question: str
    why_asked: str
    related_requirement: str
    evaluation_criteria: List[str] = Field(default_factory=list)
    resume_evidence: str = ""


class InterviewQuestionSet(BaseModel):
    questions: List[InterviewQuestion] = Field(default_factory=list)


class FollowUpAnalysis(BaseModel):
    answer_assessment: str
    completeness: Literal["strong", "partial", "weak"]
    incomplete_explanations: List[str] = Field(default_factory=list)
    vague_or_unsupported_claims: List[str] = Field(default_factory=list)
    technical_misunderstandings: List[str] = Field(default_factory=list)
    follow_up_questions: List[Dict[str, str]] = Field(default_factory=list)
    # Each item: {"question": "...", "reason": "..."}


class InterviewNotesAnalysis(BaseModel):
    summary: str
    technical_observations: List[str] = Field(default_factory=list)
    behavioral_observations: List[str] = Field(default_factory=list)
    demonstrated_competencies: List[str] = Field(default_factory=list)
    unverified_claims: List[str] = Field(default_factory=list)
    concerns: List[str] = Field(default_factory=list)
    unanswered_questions: List[str] = Field(default_factory=list)
    requirement_mapping: List[RequirementEvidence] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    candidate_info: Dict[str, str] = Field(default_factory=dict)
    job_role_info: Dict[str, str] = Field(default_factory=dict)
    interview_summary: str = ""
    technical_evaluation: str = ""
    project_understanding: str = ""
    problem_solving_assessment: str = ""
    communication_assessment: str = ""
    supporting_evidence: List[str] = Field(default_factory=list)
    unanswered_evaluation_areas: List[str] = Field(default_factory=list)
    areas_requiring_validation: List[str] = Field(default_factory=list)
    interviewer_observations: str = ""
    overall_requirement_alignment: str = ""


class AuditEntry(BaseModel):
    id: Optional[int] = None
    candidate_id: Optional[int] = None
    job_id: Optional[int] = None
    action: str
    source_type: str = ""
    source_ref: str = ""
    extracted_info: str = ""
    ai_insight: str = ""
    related_requirement: str = ""
    model_version: str = ""
    created_at: str = ""
