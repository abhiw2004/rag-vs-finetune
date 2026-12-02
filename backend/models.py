from __future__ import annotations
from pydantic import BaseModel


class AnalyzeRequest(BaseModel):
    task: str
    model: str = "gpt-4o-mini"
    test_size: int = 50
    top_k: int = 3
    api_key: str


class PerClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float


class EvalResult(BaseModel):
    method: str
    accuracy: float
    correct: int
    total: int
    avg_latency: float
    total_tokens: int


class RecommendationResult(BaseModel):
    verdict: str
    confidence: str
    rag_score: int
    ft_score: int
    reasons_rag: list[str]
    reasons_ft: list[str]
    baseline_accuracy: float
    rag_accuracy: float
    rag_lift: float
    baseline_latency: float
    rag_latency: float
    next_steps: list[str]


class AnalysisResponse(BaseModel):
    job_id: str
    dataset_stats: dict
    baseline: EvalResult
    rag: EvalResult
    recommendation: RecommendationResult
