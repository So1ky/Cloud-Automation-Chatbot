"""파이프라인·LLM Prometheus 지표 — backend `/metrics`가 기본 레지스트리를 그대로 노출한다.

- 단계 시간: graph.py `_progress_node` 래퍼와 run_pipeline(리포트)에서 기록
- LLM 호출·토큰: get_llm()이 모든 모델에 붙이는 LLMMetricsHandler가 기록
- 알려진 라벨 조합은 import 시 0으로 미리 만든다 — Prometheus increase()는 새 시계열의
  첫 증가를 못 보므로, 없으면 첫 LLM 실패가 LLMCallFailing 알림에 안 잡힌다.
"""

from __future__ import annotations

from langchain_core.callbacks import BaseCallbackHandler
from prometheus_client import Counter, Histogram

AGENTS = ("design", "develop", "verify", "report", "rag")
STAGES = ("design", "develop", "verify", "summary")

# 챗 1회 2~7분, Envoy 요청 타임아웃 600s
_BUCKETS = (5, 10, 20, 30, 60, 90, 120, 180, 300, 600)

STAGE_DURATION = Histogram(
    "cac_pipeline_stage_duration_seconds", "파이프라인 단계별 소요 시간(초)", ["stage"], buckets=_BUCKETS
)
PIPELINE_DURATION = Histogram(
    "cac_pipeline_duration_seconds", "파이프라인 전체 소요 시간(초, 리포트 포함)", buckets=_BUCKETS
)
PIPELINE_RUNS = Counter(
    "cac_pipeline_runs", "파이프라인 실행 결과 — retries는 종료 시 retry_count(error면 -)", ["result", "retries"]
)
LLM_CALLS = Counter("cac_llm_calls", "LLM 호출 수(SDK 재시도는 1회로 집계)", ["agent", "outcome"])
LLM_TOKENS = Counter("cac_llm_tokens", "LLM 토큰 수", ["agent", "type"])

for _agent in AGENTS:
    for _outcome in ("success", "error"):
        LLM_CALLS.labels(_agent, _outcome)
    for _type in ("input", "output"):
        LLM_TOKENS.labels(_agent, _type)
for _stage in STAGES:
    STAGE_DURATION.labels(_stage)


class LLMMetricsHandler(BaseCallbackHandler):
    """모델 생성자 콜백 — with_structured_output으로 감싸도 해당 모델 호출마다 실행된다."""

    def __init__(self, agent: str):
        self.agent = agent

    def on_llm_end(self, response, **kwargs) -> None:
        LLM_CALLS.labels(self.agent, "success").inc()
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
        except (AttributeError, IndexError):
            return  # 토큰 정보가 없는 응답 — 호출 수만 센다
        LLM_TOKENS.labels(self.agent, "input").inc(usage.get("input_tokens", 0))
        LLM_TOKENS.labels(self.agent, "output").inc(usage.get("output_tokens", 0))

    def on_llm_error(self, error, **kwargs) -> None:
        LLM_CALLS.labels(self.agent, "error").inc()
