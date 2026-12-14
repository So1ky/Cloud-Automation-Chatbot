"""검증 에이전트: 생성된 Terraform 코드를 3단계로 검증하고 Self-Healing 경로를 결정한다.

검증 단계:
    0. spec lint            — 명세 자체의 설계 규칙 위반 (규칙 기반, 결정적)
    1. terraform validate   — 문법·참조 오류 (CLI, 결정적)
    2. LLM 보안/모범사례 분석 — 보안 취약점, 명세-코드 불일치, deprecated 문법
    3. LLM 최적화 분석       — 요구사항 대비 오버스펙, 더 싼 대안 아키텍처
    4. Infracost 비용 분석   — 월간 예상 비용 (미설치 시 skip)

라우팅(fix_target):
    - 설계 결함 critical(spec lint 또는 LLM fix_target=design) 존재 → "design"
      (설계 결함은 코드 수정으로 해결 불가, 재설계 시 코드도 재생성되므로 문법 오류보다 우선)
    - 그 외(문법 오류, 코드 수준 critical) → "develop"
    - 통과 → None
"""

from __future__ import annotations

import os
import re
from typing import List, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables.config import ContextThreadPoolExecutor
from openai import APIConnectionError, APITimeoutError, RateLimitError
from pydantic import BaseModel, Field

from ai_engine.agents.verify.code_lint import lint_code
from ai_engine.agents.verify.hcl_lint import lint_hcl
from ai_engine.agents.verify.prompts import (
    FINOPS_TRANSLATE_PROMPT,
    OPTIMIZATION_PROMPT,
    SYSTEM_PROMPT,
)
from ai_engine.agents.verify.spec_lint import lint_spec
from ai_engine.config import get_llm
from ai_engine.agents.verify.tools import run_infracost, run_terraform_validate
from ai_engine.agents.verify.usage import build_usage, extract_monthly_users
from ai_engine.state.graph_state import GraphState


class ValidationIssue(BaseModel):
    """LLM 분석이 발견한 개별 이슈."""

    severity: Literal["critical", "warning", "info"]
    category: Literal["security", "architecture", "best_practice", "cost", "overspec"]
    description: str = Field(description="What is wrong and where (resource/file)")
    suggestion: str = Field(description="Concrete fix suggestion")
    fix_target: Literal["design", "develop"] = Field(
        description="'design' if the architecture spec itself is wrong, 'develop' if only the code is wrong"
    )


class SecurityAnalysis(BaseModel):
    """LLM structured output 루트 모델."""

    issues: List[ValidationIssue]


def _run_llm_analysis(yaml_output: str, terraform_files: dict) -> dict:
    """GPT-4o mini로 보안/아키텍처 일관성/모범사례 분석. 실패 시 skip 결과 반환."""
    code_blocks = "\n\n".join(
        f"### {name}\n```hcl\n{content}\n```" for name, content in terraform_files.items()
    )
    try:
        # API 키 미설정 시 생성자에서 예외가 발생하므로 생성도 try 안에서 수행
        llm = get_llm("verify")
        structured_llm = llm.with_structured_output(SecurityAnalysis)

        analysis: SecurityAnalysis = structured_llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"## 아키텍처 명세 (YAML)\n\n{yaml_output}\n\n"
                f"## 생성된 Terraform 코드\n\n{code_blocks}"
            )),
        ])
    except (RateLimitError, APITimeoutError, APIConnectionError) as e:
        return {"skipped": True, "reason": f"OpenAI API 오류: {e}", "issues": []}
    except Exception as e:
        return {"skipped": True, "reason": f"LLM 분석 실패: {e}", "issues": []}

    return {
        "skipped": False,
        "reason": None,
        "issues": [issue.model_dump() for issue in analysis.issues],
    }


def _run_optimization_analysis(user_requirements: str, yaml_output: str, terraform_files: dict) -> dict:
    """사용자 요구사항 대비 오버스펙/비용 최적화 여지를 LLM으로 분석한다.

    요구사항이 없으면(검증 단독 실행 등) 판단 근거가 없으므로 skip.
    """
    if not user_requirements.strip():
        return {"skipped": True, "reason": "사용자 요구사항이 없어 최적화 판단을 건너뜁니다.", "issues": []}

    code_blocks = "\n\n".join(
        f"### {name}\n```hcl\n{content}\n```" for name, content in terraform_files.items()
    )
    try:
        llm = get_llm("verify")
        structured_llm = llm.with_structured_output(SecurityAnalysis)

        analysis: SecurityAnalysis = structured_llm.invoke([
            SystemMessage(content=OPTIMIZATION_PROMPT),
            HumanMessage(content=(
                f"## 사용자 원본 요구사항\n\n{user_requirements}\n\n"
                f"## 설계된 아키텍처 명세 (YAML)\n\n{yaml_output}\n\n"
                f"## 생성된 Terraform 코드\n\n{code_blocks}"
            )),
        ])
    except (RateLimitError, APITimeoutError, APIConnectionError) as e:
        return {"skipped": True, "reason": f"OpenAI API 오류: {e}", "issues": []}
    except Exception as e:
        return {"skipped": True, "reason": f"최적화 분석 실패: {e}", "issues": []}

    return {
        "skipped": False,
        "reason": None,
        "issues": [issue.model_dump() for issue in analysis.issues],
    }


class FinopsTranslation(BaseModel):
    """FinOps 권장사항 한국어 번역 structured output 루트 모델."""

    messages: List[str] = Field(
        description="Korean translation of each recommendation, same order and count as the input list"
    )


def _translate_finops_messages(finops_issues: List[dict]) -> None:
    """Infracost FinOps 권장사항의 영어 message를 한국어로 번역한다 (in-place).

    부가 정보이므로 실패하면 영어 원문을 그대로 둔다.
    """
    if not finops_issues:
        return
    try:
        llm = get_llm("report")
        structured_llm = llm.with_structured_output(FinopsTranslation)
        numbered = "\n".join(
            f"{i + 1}. [{issue.get('policy')}] {issue.get('message')}"
            for i, issue in enumerate(finops_issues)
        )
        result: FinopsTranslation = structured_llm.invoke([
            SystemMessage(content=FINOPS_TRANSLATE_PROMPT),
            HumanMessage(content=numbered),
        ])
        if len(result.messages) == len(finops_issues):
            for issue, ko in zip(finops_issues, result.messages):
                # 모델이 입력의 번호("1. ")를 그대로 붙여 반환하는 경우 제거
                issue["message"] = re.sub(r"^\s*\d+\.\s*", "", ko)
    except Exception as e:
        print(f"[검증 에이전트] FinOps 권장사항 번역 실패 → 영어 원문 유지: {e}")


def _print_issues(issues: List[dict]) -> None:
    """이슈 본문을 한 줄씩 로그에 남긴다 (회차별 리포트는 상태에 보존되지 않아 로그가 유일한 기록)."""
    for i in issues:
        print(f"  - [{i['severity']}/{i.get('category', '-')}→{i.get('fix_target', '-')}] {i['description']}")


def _build_feedback(syntax: dict, llm_issues: List[dict], fix_target: str) -> str:
    """설계/개발 에이전트에게 되돌려 보낼 피드백 텍스트를 만든다."""
    lines: List[str] = []

    if syntax.get("errors"):
        lines.append("### Terraform validate 오류")
        for err in syntax["errors"]:
            loc = ""
            if err.get("filename"):
                loc = f" ({err['filename']}"
                loc += f":{err['line']})" if err.get("line") else ")"
            lines.append(f"- {err['summary']}{loc}")
            if err.get("detail"):
                lines.append(f"  상세: {err['detail']}")

    relevant = [i for i in llm_issues if i["severity"] == "critical" and i["fix_target"] == fix_target]
    if relevant:
        lines.append(f"### 분석 이슈 (critical, {fix_target} 대상)")
        for issue in relevant:
            lines.append(f"- [{issue['category']}] {issue['description']}")
            lines.append(f"  수정 제안: {issue['suggestion']}")

    return "\n".join(lines)


def _run_cost_analysis(terraform_files: dict, user_requirements: str) -> dict:
    """Infracost 비용 분석 + FinOps 권장사항 번역. 통과/실패 판정에는 미반영 — 리포트 용도."""
    # 요구사항에 서비스 규모가 있으면 사용량 가정을 만들어 사용량 과금 리소스 비용에 반영
    monthly_users = extract_monthly_users(user_requirements)
    usage, usage_notes = build_usage(terraform_files, monthly_users) if monthly_users else ({}, [])
    cost = run_infracost(terraform_files, usage or None)
    cost["usage_assumptions"] = (
        {"monthly_active_users": monthly_users, "notes": usage_notes}
        if usage and not cost["skipped"] else None
    )
    cost["usage_based_only"] = False
    if not cost["skipped"]:
        _translate_finops_messages(cost.get("finops_issues") or [])
        try:
            # 추정 없이 총액이 1달러 미만 = 사실상 사용량 과금 리소스뿐(서버리스). "0달러"로 오해하지 않게 표시
            cost["usage_based_only"] = not usage and float(cost["total_monthly_cost"]) < 1.0
        except (TypeError, ValueError):
            pass
    return cost


def verify_node(state: GraphState) -> dict:
    """LangGraph 노드: 3단계 검증 실행 → validation_report / fix_target / feedback 갱신."""
    yaml_output = state.get("yaml_output", "")
    terraform_files = state.get("terraform_files", {})
    user_requirements = state.get("user_requirements", "")

    # 0. 명세 자체의 설계 규칙 위반 검사 (규칙 기반, 결정적)
    print("[검증 에이전트] 아키텍처 명세 규칙 검사 중...")
    spec_issues = lint_spec(yaml_output)
    spec_criticals = [i for i in spec_issues if i["severity"] == "critical"]
    if spec_criticals:
        print(f"[검증 에이전트] 명세 설계 결함 {len(spec_criticals)}개 발견")

    # 0.5. 명세 컴포넌트 ↔ 코드 리소스 대조 (규칙 기반, 결정적)
    print("[검증 에이전트] 명세-코드 완전성 검사 중...")
    code_issues = lint_code(yaml_output, terraform_files)
    if code_issues:
        print(f"[검증 에이전트] 코드 누락 컴포넌트 {len(code_issues)}건 발견")

    # 0.6. 리소스 내부 설정 결함 (규칙 기반, 결정적 — LLM 편차 없이 매번 같은 판정)
    hcl_issues = lint_hcl(terraform_files)
    if hcl_issues:
        print(f"[검증 에이전트] 코드 설정 결함 {len(hcl_issues)}건 발견")
        _print_issues(hcl_issues)
        code_issues = code_issues + hcl_issues

    # 1~4는 서로의 결과를 쓰지 않으므로 동시에 실행한다 (verify 시간 = 합 → 가장 긴 것).
    # 로그는 결과를 모은 뒤 기존 순서대로 출력해 섞이지 않게 한다.
    # ContextThreadPoolExecutor: LangChain 실행 컨텍스트(contextvars)를 자식 스레드로 복사
    print("[검증 에이전트] validate·LLM 분석 2종·Infracost 동시 실행 중...")
    with ContextThreadPoolExecutor(max_workers=4) as pool:
        syntax_future = pool.submit(run_terraform_validate, terraform_files)
        security_future = pool.submit(_run_llm_analysis, yaml_output, terraform_files)
        optimization_future = pool.submit(
            _run_optimization_analysis, user_requirements, yaml_output, terraform_files
        )
        cost_future = pool.submit(_run_cost_analysis, terraform_files, user_requirements)
    syntax = syntax_future.result()
    security = security_future.result()
    optimization = optimization_future.result()
    cost = cost_future.result()

    # 1. terraform validate (문법 검증)
    if syntax["skipped"]:
        print(f"[검증 에이전트] validate 건너뜀: {syntax['reason']}")
    elif syntax["passed"]:
        print("[검증 에이전트] validate 통과")
    else:
        print(f"[검증 에이전트] validate 실패 (오류 {len(syntax['errors'])}개)")
        # 회차별 리포트는 상태에 보존되지 않으므로 오류 본문을 로그에 남긴다
        for err in syntax["errors"]:
            loc = f" ({err.get('filename')}:{err.get('line')})" if err.get("filename") else ""
            detail = f" — {err['detail']}" if err.get("detail") else ""
            print(f"  - {err.get('summary', '')}{loc}{detail}")

    # 2. LLM 보안/모범사례 분석
    critical_issues = [i for i in security["issues"] if i["severity"] == "critical"]
    if security["skipped"]:
        print(f"[검증 에이전트] LLM 분석 건너뜀: {security['reason']}")
    else:
        print(f"[검증 에이전트] LLM 분석 완료: 이슈 {len(security['issues'])}개 (critical {len(critical_issues)}개)")
        _print_issues(security["issues"])

    # 3. 요구사항 대비 최적화 분석 (오버스펙 / 더 싼 대안)
    optimization_criticals = [i for i in optimization["issues"] if i["severity"] == "critical"]
    if optimization["skipped"]:
        print(f"[검증 에이전트] 최적화 분석 건너뜀: {optimization['reason']}")
    else:
        print(f"[검증 에이전트] 최적화 분석 완료: 이슈 {len(optimization['issues'])}개 "
              f"(critical {len(optimization_criticals)}개)")
        _print_issues(optimization["issues"])

    # 4. Infracost 비용 분석 (통과/실패 판정에는 미반영 — 리포트 용도)
    if cost["skipped"]:
        print(f"[검증 에이전트] Infracost 건너뜀: {cost['reason']}")
    else:
        try:
            monthly = f"{float(cost['total_monthly_cost']):,.2f}"
        except (TypeError, ValueError):
            monthly = str(cost["total_monthly_cost"])
        print(f"[검증 에이전트] 월간 예상 비용: {monthly} {cost['currency']} "
              f"(비용 최적화 제안 {len(cost.get('finops_issues', []))}건)")
        assumptions = cost["usage_assumptions"]
        if assumptions:
            print(f"[검증 에이전트] 사용량 추정 기준: 월 {assumptions['monthly_active_users']:,}명, "
                  f"{', '.join(assumptions['notes'])}")

    # ─── 통과 판정 및 Self-Healing 라우팅 ───────────────────────────────
    # 수렴 보장 원칙:
    # - 결정적 검사(spec lint, code lint, terraform validate)는 항상 통과해야 한다.
    # - 비결정적인 LLM critical은 초반 N라운드(기본 2)까지만 블로킹한다.
    #   (LLM 리뷰는 라운드마다 새로운 지적을 만들어내므로, 무한정 블로킹하면 수렴하지 않음)
    # - 재설계(design)는 실행당 최대 1회 — 재설계는 코드를 처음부터 다시 만들기 때문.
    verify_round = state.get("retry_count", 0) + 1
    llm_blocking_rounds = int(os.environ.get("AI_LLM_CRITICAL_ROUNDS", "2"))
    design_heal_count = state.get("design_heal_count", 0)

    syntax_failed = (not syntax["skipped"]) and (not syntax["passed"])
    llm_criticals = critical_issues + optimization_criticals
    llm_blocking = verify_round <= llm_blocking_rounds

    deterministic_failed = syntax_failed or bool(spec_criticals) or bool(code_issues)
    passed = (not deterministic_failed) and not (llm_criticals and llm_blocking)
    accepted_with_warnings = passed and bool(llm_criticals)
    if accepted_with_warnings:
        print(f"[검증 에이전트] LLM critical {len(llm_criticals)}건은 "
              f"{llm_blocking_rounds}라운드 이후이므로 경고로 처리합니다")

    fix_target: Optional[str] = None
    if not passed:
        llm_design_criticals = (
            [i for i in llm_criticals if i["fix_target"] == "design"] if llm_blocking else []
        )
        if spec_criticals or (llm_design_criticals and design_heal_count == 0):
            # 설계 결함은 코드 수정으로 해결 불가 + 재설계하면 코드도 재생성되므로 우선.
            # 단, LLM 판단에 의한 재설계는 1회로 제한 (spec lint 위반은 예외 없이 재설계).
            fix_target = "design"
        else:
            fix_target = "develop"
    new_design_heal_count = design_heal_count + (1 if fix_target == "design" else 0)

    all_issues = spec_issues + code_issues + security["issues"] + optimization["issues"]
    feedback = "" if passed else _build_feedback(syntax, all_issues, fix_target)

    retry_count = state.get("retry_count", 0) + (0 if passed else 1)

    report = {
        "passed": passed,
        # LLM critical이 남았지만 블로킹 라운드를 지나 경고로 수용된 경우 True
        "accepted_with_warnings": accepted_with_warnings,
        "spec_lint": {"issues": spec_issues},
        "code_lint": {"issues": code_issues},
        "terraform_validate": syntax,
        "security_analysis": security,
        "optimization_analysis": optimization,
        "cost_estimate": cost,
        # 이번 실행을 포함한 총 검증 실행 횟수
        "attempts": verify_round,
    }

    status = "통과" if passed else f"실패 → {fix_target} 에이전트로 피드백 (시도 {retry_count}회)"
    print(f"[검증 에이전트] 최종 판정: {status}")

    return {
        "validation_report": report,
        "validation_passed": passed,
        "fix_target": fix_target,
        "feedback": feedback,
        "retry_count": retry_count,
        "design_heal_count": new_design_heal_count,
        "messages": [AIMessage(content=f"검증 결과: {status}")],
    }
