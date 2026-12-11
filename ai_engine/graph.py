"""LangGraph 그래프 정의: 설계 → 개발 → 검증 에이전트 워크플로우 (Self-Healing 포함).

전체 파이프라인:

    START → design_agent → develop_agent → verify_agent ─┬─ 통과/재시도 초과 → END
                ↑                ↑                        │
                │                └── 코드 오류(develop) ──┤
                └──── 아키텍처 오류(design) ──────────────┘
"""

from __future__ import annotations

import logging
import os
from typing import Callable

import yaml
from langchain_core.runnables import RunnableConfig

from langgraph.graph import END, START, StateGraph

from ai_engine.agents.design.agent import design_node
from ai_engine.agents.develop.agent import develop_node
from ai_engine.agents.verify.agent import verify_node
from ai_engine.metrics import PIPELINE_DURATION, PIPELINE_RUNS, STAGE_DURATION
from ai_engine.state.graph_state import GraphState

logger = logging.getLogger(__name__)

# Self-Healing 최대 재시도 횟수 (초과 시 마지막 결과와 리포트를 그대로 반환)
MAX_HEAL_RETRIES = int(os.environ.get("AI_MAX_HEAL_RETRIES", "2"))

# 실행 결과 라벨 조합을 0으로 미리 생성 (increase()가 새 시계열의 첫 증가를 못 보는 문제)
for _retries in range(MAX_HEAL_RETRIES + 1):
    PIPELINE_RUNS.labels("passed", str(_retries))
PIPELINE_RUNS.labels("failed", str(MAX_HEAL_RETRIES + 1))
PIPELINE_RUNS.labels("error", "-")


def _initial_state(**overrides) -> GraphState:
    """모든 키가 채워진 초기 상태를 만든다."""
    state: GraphState = {
        "user_requirements": "",
        "rag_context": "",
        "yaml_output": "",
        "previous_yaml": "",
        "terraform_files": {},
        "validation_report": {},
        "validation_passed": False,
        "fix_target": None,
        "feedback": "",
        "retry_count": 0,
        "design_heal_count": 0,
        "messages": [],
    }
    state.update(overrides)
    return state


# ─── 라우팅 ──────────────────────────────────────────────────────────────────

def route_after_verify(state: GraphState) -> str:
    """검증 결과에 따라 Self-Healing 경로를 결정한다.

    - 통과 → END
    - 재시도 횟수 초과 → END (마지막 결과 + 검증 리포트 반환)
    - 아키텍처 문제 → design_agent 재실행
    - 코드 문제 → develop_agent 재실행
    """
    if state.get("validation_passed"):
        return "end"
    if state.get("retry_count", 0) > MAX_HEAL_RETRIES:
        print(f"[워크플로우] 재시도 {MAX_HEAL_RETRIES}회 초과 — 마지막 결과를 반환합니다.")
        return "end"
    return state.get("fix_target") or "develop"


# ─── 그래프 빌드 (모듈 로드 시 1회 컴파일) ──────────────────────────────────

def build_design_graph():
    """설계 에이전트만 포함한 그래프."""
    graph = StateGraph(GraphState)
    graph.add_node("design_agent", design_node)
    graph.add_edge(START, "design_agent")
    graph.add_edge("design_agent", END)
    return graph.compile()


def build_develop_graph():
    """개발 에이전트만 포함한 그래프."""
    graph = StateGraph(GraphState)
    graph.add_node("develop_agent", develop_node)
    graph.add_edge(START, "develop_agent")
    graph.add_edge("develop_agent", END)
    return graph.compile()


def build_verify_graph():
    """검증 에이전트만 포함한 그래프 (단독 검증용 — Self-Healing 없음)."""
    graph = StateGraph(GraphState)
    graph.add_node("verify_agent", verify_node)
    graph.add_edge(START, "verify_agent")
    graph.add_edge("verify_agent", END)
    return graph.compile()


def _emit_progress(emit, stage: str, message: str) -> None:
    """진행 알림은 부가 기능이므로 콜백 예외가 파이프라인(크리티컬 경로)을 중단시키지 않게 삼킨다."""
    if not emit:
        return
    try:
        emit(stage, message)
    except Exception:
        logger.warning("진행 알림 콜백 실패 (stage=%s) — 파이프라인은 계속 진행", stage, exc_info=True)


def _progress_node(node, stage: str, message: str):
    """기존 노드를 실행하기 전에 해당 요청의 진행 단계 알림을 보낸다."""
    def run(state: GraphState, config: RunnableConfig):
        emit = config.get("configurable", {}).get("on_progress")
        retry = state.get("retry_count", 0)
        _emit_progress(emit, stage, f"{message} (수정 {retry}회차)" if retry else message)
        with STAGE_DURATION.labels(stage).time():  # 예외로 끝나도 기록
            return node(state)
    return run


def build_graph():
    """설계 → 개발 → 검증 (+Self-Healing 루프) 전체 파이프라인 그래프."""
    graph = StateGraph(GraphState)

    graph.add_node("design_agent", _progress_node(design_node, "design", "아키텍처 설계 중"))
    graph.add_node("develop_agent", _progress_node(develop_node, "develop", "Terraform 코드 생성 중"))
    graph.add_node("verify_agent", _progress_node(verify_node, "verify", "검증 중"))

    graph.add_edge(START, "design_agent")
    graph.add_edge("design_agent", "develop_agent")
    graph.add_edge("develop_agent", "verify_agent")
    graph.add_conditional_edges(
        "verify_agent",
        route_after_verify,
        {
            "design": "design_agent",
            "develop": "develop_agent",
            "end": END,
        },
    )

    return graph.compile()


# 요청마다 다시 컴파일하지 않도록 모듈 로드 시 1회 컴파일해 재사용
_design_app = build_design_graph()
_develop_app = build_develop_graph()
_verify_app = build_verify_graph()
_pipeline_app = build_graph()


# ─── 실행 헬퍼 ───────────────────────────────────────────────────────────────

def run_design_agent(user_requirements: str, previous_yaml: str | None = None) -> dict:
    """설계 에이전트만 실행한다. previous_yaml이 있으면 멀티턴 수정 설계."""
    result = _design_app.invoke(
        _initial_state(user_requirements=user_requirements, previous_yaml=previous_yaml or "")
    )
    return {
        "yaml_output": result["yaml_output"],
        "rag_context": result["rag_context"],
    }


def run_develop_agent(yaml_output: str) -> dict:
    """개발 에이전트만 실행한다. 설계 결과(yaml_output)를 직접 넘길 때 사용."""
    result = _develop_app.invoke(_initial_state(yaml_output=yaml_output))
    return {
        "terraform_files": result["terraform_files"],
    }


def run_verify_agent(yaml_output: str, terraform_files: dict) -> dict:
    """검증 에이전트만 실행한다 (Self-Healing 없이 검증 리포트만)."""
    result = _verify_app.invoke(
        _initial_state(yaml_output=yaml_output, terraform_files=terraform_files)
    )
    return {
        "validation_report": result["validation_report"],
        "validation_passed": result["validation_passed"],
    }


def _architecture_name(yaml_text: str | None) -> str | None:
    try:
        return (yaml.safe_load(yaml_text or "") or {}).get("architecture", {}).get("name")
    except (yaml.YAMLError, AttributeError):
        return None


@PIPELINE_DURATION.time()
def run_pipeline(
    user_requirements: str,
    previous_yaml: str | None = None,
    on_progress: Callable[[str, str], None] | None = None,
) -> dict:
    """설계 → 개발 → 검증(Self-Healing) 전체 파이프라인을 실행한다.

    previous_yaml: 멀티턴 대화에서 직전 턴에 확정된 설계 YAML.
    주어지면 설계 에이전트가 기존 설계를 최소 변경으로 수정한다.
    """
    from ai_engine.report import generate_user_summary

    # 재귀 한도: 노드 수(3) × (1 + 최대 재시도) + 여유
    recursion_limit = 3 * (MAX_HEAL_RETRIES + 1) + 5
    try:
        result = _pipeline_app.invoke(
            _initial_state(
                user_requirements=user_requirements, previous_yaml=previous_yaml or ""
            ),
            config={"recursion_limit": recursion_limit, "configurable": {"on_progress": on_progress}},
        )
    except Exception:
        PIPELINE_RUNS.labels("error", "-").inc()
        raise
    PIPELINE_RUNS.labels(
        "passed" if result["validation_passed"] else "failed", str(result["retry_count"])
    ).inc()

    # 검증 결과를 사용자용 설명문으로 변환 (다이어그램·코드와 함께 사용자에게 전달)
    print("[리포트] 사용자용 검증 설명문 생성 중...")
    _emit_progress(on_progress, "summary", "검증 설명문 생성 중")
    # 설계가 기존과 무관한 새 시스템으로 판단했으면(이름 변경) 수정 턴이 아니므로
    # 리포트에 이전 설계를 넘기지 않는다 — 넘기면 무관한 두 YAML로 "변경 사항"을 지어낸다
    if previous_yaml and _architecture_name(previous_yaml) != _architecture_name(result["yaml_output"]):
        previous_yaml = None
    with STAGE_DURATION.labels("summary").time():
        validation_summary = generate_user_summary(
            result["validation_report"],
            result["validation_passed"],
            previous_yaml=previous_yaml,
            yaml_output=result["yaml_output"],
        )

    return {
        "yaml_output": result["yaml_output"],
        "rag_context": result["rag_context"],
        "terraform_files": result["terraform_files"],
        "validation_report": result["validation_report"],
        "validation_passed": result["validation_passed"],
        "validation_summary": validation_summary,
    }
