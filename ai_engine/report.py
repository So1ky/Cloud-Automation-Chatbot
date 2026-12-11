"""검증 리포트 → 사용자용 설명문 생성.

파이프라인이 다이어그램과 Terraform 코드를 반환할 때, 검증 결과(통과 여부, 남은 경고,
예상 비용)를 비전문가도 이해할 수 있는 한국어 설명문(마크다운)으로 함께 제공한다.

LLM 호출이 실패해도 설명문 없이 파이프라인이 죽지 않도록 템플릿 폴백을 갖는다.
"""

from __future__ import annotations

import json
import re
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage

from ai_engine.config import get_llm

SUMMARY_PROMPT = """당신은 클라우드 인프라 컨설턴트입니다. AI가 자동 생성한 AWS 인프라
(아키텍처 다이어그램 + Terraform 코드)의 검증 결과를 사용자에게 설명하는 글을 씁니다.

독자는 클라우드 비전문가일 수 있습니다. 다음 원칙을 지키세요:
1. 한국어 마크다운으로 작성하고, 전체 길이는 400자~900자 정도로 간결하게.
2. 첫 문단: 전체 결과 요약 — 코드가 검증을 통과했는지, 바로 사용해도 되는 수준인지.
3. 경고가 있다면 "## 배포 전 확인이 필요한 사항" 섹션에서 각 경고를 설명:
   - 무엇이 문제인지 한 문장으로
   - 왜 치명적이지 않은지 (배포 자체는 가능함을 명확히)
   - 사용자가 무엇을 하면 되는지 구체적 행동 한 가지
4. 비용 정보가 있으면 "## 예상 비용" 섹션에 월 예상 비용과 비용의 대부분을 차지하는
   리소스 2~3개를 언급. 절감 팁이 있으면 한 줄 덧붙이기.
   비용 1위 리소스는 components(과금 구성요소)로 금액이 어디서 나오는지 한 문장으로 풀어 쓸 것
   (예: "대부분은 인스턴스 사용 시간 약 $341이고, 스토리지 500GB가 약 $70"). 구성요소 이름에
   "Extended support"처럼 부가 요금이 있으면 반드시 그 항목과 금액을 언급할 것.
   usage_based_only가 true이면(총액 1달러 미만) "월 예상 비용이 0달러"라거나 "비용이 발생하는
   리소스가 없다"고 쓰지 말 것 — 금액 대신 "고정 비용은 없고 사용량에 따라 과금되는 구성"이라고 쓰고,
   Lambda·API Gateway·DynamoDB 온디맨드·S3처럼 요청 수·실행 시간·저장 용량에 비례해 과금된다고 설명할 것.
   usage_assumptions가 있으면 total_monthly_cost_usd는 그 가정으로 계산한 추정치다 —
   "월 사용자 N명 기준 약 $X(가정에 따른 추정치)"로 쓰고 notes의 가정을 한 문장으로 덧붙일 것.
5. verify_attempts가 2 이상일 때만 "AI가 검증 과정에서 발견된 문제를 자동으로 수정했다"는
   취지를 한 문장으로 언급하세요. verify_attempts가 1이면 자동 수정 이야기를 아예 하지 마세요.
6. 과장하거나 겁주지 말 것. 사실에 없는 내용을 지어내지 말 것.
7. 제공된 JSON에 없는 정보는 쓰지 말 것.
8. "이전 설계 YAML"과 "이번 설계 YAML"이 함께 제공되면(수정 요청 턴), 글 맨 앞에
   "## 변경 사항" 섹션을 두고 두 YAML을 비교해 실제로 바뀐 점만 2~4개 불릿으로 쓰세요
   (추가/제거/교체된 서비스와 그로 인한 부수 정리 사항). 바뀌지 않은 부분은 나열하지 마세요.
   이전 설계가 제공되지 않으면 이 섹션을 만들지 마세요."""


def _digest(report: dict, passed: bool) -> dict:
    """리포트에서 설명문 생성에 필요한 부분만 추린다 (토큰 절약)."""
    security = report.get("security_analysis", {}) or {}
    optimization = report.get("optimization_analysis", {}) or {}
    cost = report.get("cost_estimate", {}) or {}

    issues: List[dict] = []
    for issue in (security.get("issues") or []) + (optimization.get("issues") or []):
        issues.append({
            "severity": issue.get("severity"),
            "category": issue.get("category"),
            "description": issue.get("description"),
            "suggestion": issue.get("suggestion"),
        })

    return {
        "passed": passed,
        "accepted_with_warnings": report.get("accepted_with_warnings", False),
        "verify_attempts": report.get("attempts", 1),
        "terraform_validate_passed": (report.get("terraform_validate") or {}).get("passed"),
        "issues": issues[:8],
        "cost": {
            "skipped": cost.get("skipped", True),
            "total_monthly_cost_usd": cost.get("total_monthly_cost"),
            # 사용량 과금 리소스뿐이라 총액이 0에 가까운 경우 (verify_node가 판정)
            "usage_based_only": bool(cost.get("usage_based_only")),
            # 요구사항의 서비스 규모로 사용량을 가정해 추정한 경우 {"monthly_active_users", "notes"}
            "usage_assumptions": cost.get("usage_assumptions"),
            "top_resources": (cost.get("resources") or [])[:3],
            "finops_tips": [f.get("policy") for f in (cost.get("finops_issues") or [])[:3]],
        },
    }


_USAGE_BASED_COST_SECTION = (
    "## 예상 비용\n고정 비용은 없고 사용량에 따라 과금되는 구성입니다. 트래픽이 없을 때는 0에 가깝고, "
    "요청 수·실행 시간·저장 용량에 비례해 비용이 발생합니다."
)
# "0달러", "$0", "$0.00" 같은 총액 0 표현 (10달러·$0.40 등은 제외)
_ZERO_COST_RE = re.compile(r"(?<![\d.,])0(?:\.0+)?\s*달러|\$\s*0(?:\.0+)?(?![\d.])")


def _fix_usage_based_cost(text: str) -> str:
    """사용량 과금 구성인데 LLM이 비용 섹션을 빼거나 "0달러"로 쓴 경우 결정적 문구로 바로잡는다."""
    section = re.search(r"^## 예상 비용[^\n]*\n.*?(?=^## |\Z)", text, flags=re.MULTILINE | re.DOTALL)
    if section is None:
        if "사용량" in text and not _ZERO_COST_RE.search(text):
            return text
        return text + "\n\n" + _USAGE_BASED_COST_SECTION
    # 섹션 뒤에 제목 없는 다른 문단이 이어질 수 있으므로, "0달러" 문단만 빼고 나머지는 보존한다
    body = section.group(0).partition("\n")[2]
    blocks = [b for b in re.split(r"\n\s*\n", body) if b.strip()]
    kept = [b for b in blocks if not _ZERO_COST_RE.search(b)]
    if len(kept) == len(blocks) and "사용량" in body:
        return text
    fixed = "\n\n".join([_USAGE_BASED_COST_SECTION] + kept)
    return text[:section.start()] + fixed + "\n\n" + text[section.end():]


def _add_usage_assumptions(text: str, assumptions: dict) -> str:
    """추정 금액인데 LLM이 기준(월 사용자 수)을 빠뜨린 경우 비용 섹션 끝에 결정적으로 덧붙인다."""
    users = f"{assumptions['monthly_active_users']:,}명"
    if users in text:
        return text
    note = f"※ 위 금액은 월 사용자 {users} 기준으로 사용량을 가정한 추정치입니다"
    if assumptions.get("notes"):
        note += f" (가정: {', '.join(assumptions['notes'])})"
    note += ". 실제 비용은 사용량에 따라 달라집니다."
    section = re.search(r"^## 예상 비용[^\n]*\n.*?(?=^## |\Z)", text, flags=re.MULTILINE | re.DOTALL)
    if section is None:
        return text + "\n\n" + note
    return text[:section.end()].rstrip() + "\n\n" + note + "\n\n" + text[section.end():]


def _fallback_summary(digest: dict) -> str:
    """LLM 실패 시 사용하는 결정적 템플릿."""
    lines = []
    if digest["passed"]:
        if digest["accepted_with_warnings"] or digest["issues"]:
            lines.append("생성된 인프라 코드는 문법·설계 검증을 통과했습니다. "
                         "배포는 가능하지만, 아래 확인 사항을 검토해 보시길 권합니다.")
        else:
            lines.append("생성된 인프라 코드는 모든 검증을 통과했습니다.")
    else:
        lines.append("일부 검증을 통과하지 못했습니다. 아래 사항을 확인해 주세요.")

    if digest["issues"]:
        lines.append("\n## 배포 전 확인이 필요한 사항")
        for issue in digest["issues"]:
            lines.append(f"- ({issue['severity']}) {issue['description']}")
            if issue.get("suggestion"):
                lines.append(f"  - 권장 조치: {issue['suggestion']}")

    cost = digest["cost"]
    if cost.get("usage_based_only"):
        lines.append("\n" + _USAGE_BASED_COST_SECTION)
    elif not cost["skipped"] and cost["total_monthly_cost_usd"]:
        try:
            total = f"${float(cost['total_monthly_cost_usd']):,.2f}"
        except (TypeError, ValueError):
            total = str(cost["total_monthly_cost_usd"])
        assumptions = cost.get("usage_assumptions")
        if assumptions:
            lines.append(f"\n## 예상 비용\n- 월 사용자 {assumptions['monthly_active_users']:,}명 기준 "
                         f"약 {total} (USD, 가정에 따른 추정치)")
            if assumptions.get("notes"):
                lines.append(f"- 가정: {', '.join(assumptions['notes'])}")
        else:
            lines.append(f"\n## 예상 비용\n- 월 예상 비용: 약 {total} (USD)")
        for res in cost["top_resources"]:
            try:
                lines.append(f"- {res['name']}: ${float(res['monthly_cost']):,.2f}/월")
            except (TypeError, ValueError, KeyError):
                continue
            for comp in res.get("components") or []:
                try:
                    lines.append(f"  - {comp['name']}: ${float(comp['monthly_cost']):,.2f}")
                except (TypeError, ValueError, KeyError):
                    pass

    return "\n".join(lines)


def generate_user_summary(
    validation_report: dict,
    validation_passed: bool,
    previous_yaml: str | None = None,
    yaml_output: str | None = None,
) -> str:
    """검증 리포트를 사용자용 한국어 설명문(마크다운)으로 변환한다.

    previous_yaml이 있으면(멀티턴 수정 턴) 이전/이번 설계 YAML을 함께 넘겨
    설명문 맨 앞에 "## 변경 사항" 섹션을 생성하게 한다.
    """
    digest = _digest(validation_report or {}, validation_passed)

    human_content = (
        "다음 검증 결과 JSON을 바탕으로 사용자에게 전달할 설명문을 작성하세요.\n\n"
        f"```json\n{json.dumps(digest, ensure_ascii=False, indent=2)}\n```"
    )
    if previous_yaml and yaml_output:
        human_content += (
            f"\n\n## 이전 설계 YAML\n\n```yaml\n{previous_yaml}\n```\n\n"
            f"## 이번 설계 YAML\n\n```yaml\n{yaml_output}\n```"
        )

    try:
        llm = get_llm("report")
        response = llm.invoke([
            SystemMessage(content=SUMMARY_PROMPT),
            HumanMessage(content=human_content),
        ])
        text = (response.content or "").strip()
        if text:
            # 서버리스(총액 ≈ 0)에서 LLM이 비용 섹션을 빼거나 "월 0달러"로 쓰는 일이 잦아 결정적으로 보강
            if digest["cost"].get("usage_based_only"):
                text = _fix_usage_based_cost(text)
            elif digest["cost"].get("usage_assumptions"):
                text = _add_usage_assumptions(text, digest["cost"]["usage_assumptions"])
            return text.rstrip()
    except Exception as e:
        print(f"[리포트] 설명문 LLM 생성 실패 → 템플릿 사용: {e}")

    return _fallback_summary(digest)
