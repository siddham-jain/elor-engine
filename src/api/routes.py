from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.gap_analysis import analyze_gap
from src.learning import LearningStore, build_learning_event
from src.models import Answer, GapAnalysis, HumanAnswer, Metrics, Question, SourceType
from src.rag import run_ingestion
from src.rag.retrieval import retrieve
from src.reasoning import generate_answer
from src.reasoning.providers import LLMProvider
from src.api.dependencies import get_learning_store, get_provider

templates = Jinja2Templates(directory="src/templates")

router = APIRouter()


class CreateQuestionRequest(BaseModel):
    """Request body for creating a new question."""

    question: str = Field(..., min_length=1, max_length=500)
    source: SourceType = Field(default="slack")


class CreateHumanAnswerRequest(BaseModel):
    """Request body for submitting a human expert answer."""

    text: str = Field(..., min_length=1)
    cited_sources: list[str] = Field(default_factory=list)


class QuestionAnswerResponse(BaseModel):
    """Response containing the created question and its AI answer."""

    question: Question
    answer: Answer


class QuestionDetailResponse(BaseModel):
    """Response containing a question and all its AI answers."""

    question: Question
    answers: list[Answer]


class MetricsResponse(BaseModel):
    """Response containing metrics for a question."""

    metrics: list[Metrics]


class DashboardDataResponse(BaseModel):
    """Aggregate metrics for the dashboard."""

    total_questions: int
    total_answers: int
    total_human_answers: int
    total_gap_analyses: int
    average_similarity_v1: float | None
    average_root_cause_v1: float | None
    average_evidence_v1: float | None
    average_similarity_v2: float | None
    average_root_cause_v2: float | None
    average_evidence_v2: float | None
    improvement_similarity: float | None
    improvement_root_cause: float | None
    improvement_evidence: float | None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str


def _is_htmx(request: Request) -> bool:
    """Check if the request comes from HTMX."""
    return request.headers.get("HX-Request") == "true"


def _build_dashboard_data(request: Request) -> DashboardDataResponse:
    """Compute aggregate dashboard metrics from app state."""
    metrics = request.app.state.metrics

    v1_metrics: list[Metrics] = []
    v2_metrics: list[Metrics] = []
    for mlist in metrics.values():
        for m in mlist:
            if m.version == 1:
                v1_metrics.append(m)
            elif m.version == 2:
                v2_metrics.append(m)

    def avg(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    avg_sim_v1 = avg([m.similarity_score for m in v1_metrics])
    avg_rc_v1 = avg([m.root_cause_match for m in v1_metrics])
    avg_ev_v1 = avg([m.evidence_coverage for m in v1_metrics])
    avg_sim_v2 = avg([m.similarity_score for m in v2_metrics])
    avg_rc_v2 = avg([m.root_cause_match for m in v2_metrics])
    avg_ev_v2 = avg([m.evidence_coverage for m in v2_metrics])

    return DashboardDataResponse(
        total_questions=len(request.app.state.questions),
        total_answers=sum(len(a) for a in request.app.state.answers.values()),
        total_human_answers=len(request.app.state.human_answers),
        total_gap_analyses=sum(len(g) for g in request.app.state.gap_analyses.values()),
        average_similarity_v1=avg_sim_v1,
        average_root_cause_v1=avg_rc_v1,
        average_evidence_v1=avg_ev_v1,
        average_similarity_v2=avg_sim_v2,
        average_root_cause_v2=avg_rc_v2,
        average_evidence_v2=avg_ev_v2,
        improvement_similarity=(avg_sim_v2 - avg_sim_v1)
        if avg_sim_v1 is not None and avg_sim_v2 is not None
        else None,
        improvement_root_cause=(avg_rc_v2 - avg_rc_v1)
        if avg_rc_v1 is not None and avg_rc_v2 is not None
        else None,
        improvement_evidence=(avg_ev_v2 - avg_ev_v1)
        if avg_ev_v1 is not None and avg_ev_v2 is not None
        else None,
    )


@router.post("/api/questions", response_model=None)
async def create_question(
    payload: CreateQuestionRequest,
    request: Request,
    provider: LLMProvider = Depends(get_provider),
):
    """Accept a question, run retrieval + reasoning, and return the AI answer.

    Returns HTML partial for HTMX requests, JSON otherwise.
    """
    qid = f"q_{uuid.uuid4().hex[:8]}"
    question = Question(
        id=qid,
        text=payload.question,
        source=payload.source,
        timestamp=datetime.now(timezone.utc),
    )
    request.app.state.questions[qid] = question

    evidence = await retrieve(payload.question)
    answer = await generate_answer(
        question=payload.question,
        evidence=evidence,
        provider=provider,
        question_id=qid,
    )

    request.app.state.answers.setdefault(qid, []).append(answer)

    if _is_htmx(request):
        response = templates.TemplateResponse(
            request,
            "answer_card.html",
            {"answer": answer, "question": question},
        )
        response.headers["HX-Trigger"] = "questionAdded"
        return response

    return QuestionAnswerResponse(question=question, answer=answer)


@router.get("/api/questions", response_model=list[Question])
async def list_questions(request: Request) -> list[Question]:
    """List all submitted questions."""
    return list(request.app.state.questions.values())


@router.get("/api/questions/feed", response_class=HTMLResponse)
async def question_feed(request: Request) -> HTMLResponse:
    """Render the question list partial for HTMX refresh."""
    questions = list(request.app.state.questions.values())
    return templates.TemplateResponse(
        request,
        "question_feed.html",
        {"questions": questions},
    )


@router.get("/api/questions/{question_id}", response_model=QuestionDetailResponse)
async def get_question_detail(
    question_id: str,
    request: Request,
) -> QuestionDetailResponse:
    """Get a question and all its AI answers."""
    question = request.app.state.questions.get(question_id)
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")
    answers = request.app.state.answers.get(question_id, [])
    return QuestionDetailResponse(question=question, answers=answers)


@router.post(
    "/api/questions/{question_id}/human-answer",
    response_model=None,
)
async def submit_human_answer(
    question_id: str,
    payload: CreateHumanAnswerRequest,
    request: Request,
    provider: LLMProvider = Depends(get_provider),
    learning_store: LearningStore = Depends(get_learning_store),
):
    """Store a human answer, run gap analysis, and capture a learning event.

    Returns HTML partial for HTMX requests, JSON otherwise.
    """
    question = request.app.state.questions.get(question_id)
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")

    human_answer = HumanAnswer(
        id=f"ha_{uuid.uuid4().hex[:8]}",
        question_id=question_id,
        text=payload.text,
        cited_sources=payload.cited_sources,
        timestamp=datetime.now(timezone.utc),
    )
    request.app.state.human_answers[question_id] = human_answer

    answers = request.app.state.answers.get(question_id, [])
    if not answers:
        raise HTTPException(
            status_code=400, detail="No AI answer available for gap analysis"
        )

    latest_answer = answers[-1]
    evidence_sources = payload.cited_sources

    gap = await analyze_gap(
        question=question.text,
        ai_answer=latest_answer,
        human_answer=human_answer,
        evidence_sources=evidence_sources,
        provider=provider,
    )

    request.app.state.gap_analyses.setdefault(question_id, []).append(gap)

    metrics = Metrics(
        id=f"met_{uuid.uuid4().hex[:8]}",
        question_id=question_id,
        similarity_score=gap.similarity_score,
        root_cause_match=gap.root_cause_match,
        evidence_coverage=gap.evidence_coverage,
        version=latest_answer.version,
        timestamp=datetime.now(timezone.utc),
    )
    request.app.state.metrics.setdefault(question_id, []).append(metrics)

    event = build_learning_event(question_id, gap)
    learning_store.add_event(event)

    if _is_htmx(request):
        return templates.TemplateResponse(
            request,
            "gap_analysis.html",
            {"gap_analysis": gap, "question": question, "learning_event": event},
        )

    return gap


@router.post("/api/questions/{question_id}/rerun", response_model=None)
async def rerun_question(
    question_id: str,
    request: Request,
    provider: LLMProvider = Depends(get_provider),
    learning_store: LearningStore = Depends(get_learning_store),
):
    """Re-run AI reasoning with learning events injected (V2+ answer).

    Returns HTML partial for HTMX requests, JSON otherwise.
    """
    question = request.app.state.questions.get(question_id)
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")

    existing_answers = request.app.state.answers.get(question_id, [])
    if not existing_answers:
        raise HTTPException(
            status_code=400,
            detail="No prior AI answer available for rerun. Create a question first.",
        )

    next_version = max(a.version for a in existing_answers) + 1

    evidence = await retrieve(question.text)
    answer = await generate_answer(
        question=question.text,
        evidence=evidence,
        provider=provider,
        learning_store=learning_store,
        question_id=question_id,
    )

    answer.version = next_version
    request.app.state.answers.setdefault(question_id, []).append(answer)

    if _is_htmx(request):
        return templates.TemplateResponse(
            request,
            "answer_card.html",
            {"answer": answer, "question": question},
        )

    return answer


@router.get("/api/questions/{question_id}/metrics", response_model=MetricsResponse)
async def get_question_metrics(
    question_id: str,
    request: Request,
) -> MetricsResponse:
    """Return V1 and V2 metrics for a question."""
    if question_id not in request.app.state.questions:
        raise HTTPException(status_code=404, detail="Question not found")
    metrics = request.app.state.metrics.get(question_id, [])
    return MetricsResponse(metrics=metrics)


@router.get("/api/dashboard/data", response_model=DashboardDataResponse)
async def get_dashboard_data(request: Request) -> DashboardDataResponse:
    """Return aggregate metrics across all questions."""
    return _build_dashboard_data(request)


@router.post("/api/ingest")
async def trigger_ingest() -> dict:
    """Trigger re-ingestion of scenario data into ChromaDB (idempotent)."""
    await asyncio.to_thread(run_ingestion)
    return {"status": "ingested"}


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok")


@router.get("/demo", response_class=HTMLResponse)
async def demo_page(request: Request) -> HTMLResponse:
    """Render the guided demo page with pre-loaded scenario data."""
    scenario_path = Path("data/scenarios/scenario_04_strategy_degradation.json")
    with open(scenario_path) as f:
        scenario = json.load(f)

    expert_answer = scenario.get("expert_answer", {})
    slack_messages = scenario.get("slack_threads", [])

    context = {
        "question_text": scenario.get("question", ""),
        "expert_answer_text": expert_answer.get("text", ""),
        "cited_sources": expert_answer.get("cited_sources", []),
        "root_cause": expert_answer.get("root_cause", ""),
        "slack_messages": slack_messages,
        "nav_active": "demo",
    }
    return templates.TemplateResponse(request, "demo.html", context)


@router.get(
    "/api/questions/{question_id}/learning-event",
    response_model=None,
)
async def get_learning_event(
    question_id: str,
    request: Request,
    learning_store: LearningStore = Depends(get_learning_store),
):
    """Return the latest learning event for a question, or 404 if none exists."""
    events = learning_store.get_events_for_question(question_id)
    if not events:
        raise HTTPException(
            status_code=404,
            detail=f"No learning event found for question {question_id}",
        )
    latest_event = events[-1]
    return latest_event


@router.get("/", response_class=HTMLResponse)
async def home_page(request: Request) -> HTMLResponse:
    """Render the question feed home page."""
    questions = list(request.app.state.questions.values())
    return templates.TemplateResponse(
        request, "index.html", {"questions": questions, "nav_active": "questions"}
    )


@router.get("/questions", response_class=HTMLResponse)
async def questions_page(request: Request) -> HTMLResponse:
    """Render the question feed page (alias for /)."""
    questions = list(request.app.state.questions.values())
    return templates.TemplateResponse(
        request, "index.html", {"questions": questions, "nav_active": "questions"}
    )


@router.get("/questions/{question_id}", response_class=HTMLResponse)
async def question_detail_page(question_id: str, request: Request) -> HTMLResponse:
    """Render the question detail page with AI answer and gap analysis."""
    question = request.app.state.questions.get(question_id)
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")
    answers = request.app.state.answers.get(question_id, [])
    gap_analyses = request.app.state.gap_analyses.get(question_id, [])
    gap_analysis = gap_analyses[-1] if gap_analyses else None
    return templates.TemplateResponse(
        request,
        "question_detail.html",
        {
            "question": question,
            "answers": answers,
            "gap_analysis": gap_analysis,
            "nav_active": "questions",
        },
    )


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request) -> HTMLResponse:
    """Render the dashboard page with aggregate metrics."""
    questions = list(request.app.state.questions.values())
    metrics = request.app.state.metrics

    per_question: dict[str, dict] = {}
    for qid in request.app.state.questions:
        q_metrics = metrics.get(qid, [])
        v1 = next((m for m in q_metrics if m.version == 1), None)
        v2 = next((m for m in q_metrics if m.version == 2), None)
        per_question[qid] = {"v1": v1, "v2": v2}

    data = _build_dashboard_data(request)

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "questions": questions,
            "data": data,
            "per_question": per_question,
            "nav_active": "dashboard",
        },
    )