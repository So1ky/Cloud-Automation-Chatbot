"""실제 모델 호출 없이 Prometheus 지표 계측을 검증한다 (실행: .venv/bin/python -m unittest ai_engine.test_metrics -v)."""
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from prometheus_client import REGISTRY


def sample(name, **labels):
    """현재 지표 값(없으면 0)."""
    return REGISTRY.get_sample_value(name, labels) or 0.0


class _FailingChatModel(GenericFakeChatModel):
    """항상 예외를 던지는 가짜 모델 — LLM 실패(크레딧 소진 등) 재현용."""

    def _generate(self, *args, **kwargs):
        raise RuntimeError("429 insufficient_quota")


class LLMMetricsHandlerTests(unittest.TestCase):
    def test_success_counts_call_and_tokens(self):
        from ai_engine.metrics import LLMMetricsHandler

        message = AIMessage(content="ok", usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150})
        llm = GenericFakeChatModel(messages=iter([message]), callbacks=[LLMMetricsHandler("design")])
        before = (
            sample("cac_llm_calls_total", agent="design", outcome="success"),
            sample("cac_llm_tokens_total", agent="design", type="input"),
            sample("cac_llm_tokens_total", agent="design", type="output"),
        )
        llm.invoke("hi")
        self.assertEqual(sample("cac_llm_calls_total", agent="design", outcome="success") - before[0], 1)
        self.assertEqual(sample("cac_llm_tokens_total", agent="design", type="input") - before[1], 120)
        self.assertEqual(sample("cac_llm_tokens_total", agent="design", type="output") - before[2], 30)

    def test_missing_usage_still_counts_call(self):
        from ai_engine.metrics import LLMMetricsHandler

        llm = GenericFakeChatModel(messages=iter(["no usage"]), callbacks=[LLMMetricsHandler("rag")])
        before = sample("cac_llm_calls_total", agent="rag", outcome="success")
        llm.invoke("hi")
        self.assertEqual(sample("cac_llm_calls_total", agent="rag", outcome="success") - before, 1)

    def test_error_counts_failure(self):
        from ai_engine.metrics import LLMMetricsHandler

        llm = _FailingChatModel(messages=iter([]), callbacks=[LLMMetricsHandler("develop")])
        before = sample("cac_llm_calls_total", agent="develop", outcome="error")
        with self.assertRaises(RuntimeError):
            llm.invoke("hi")
        self.assertEqual(sample("cac_llm_calls_total", agent="develop", outcome="error") - before, 1)

    def test_known_label_combinations_are_preinitialized(self):
        import ai_engine.metrics  # noqa: F401 — import만으로 0 시계열이 생겨야 한다

        for agent in ("design", "develop", "verify", "report", "rag"):
            for outcome in ("success", "error"):
                self.assertIsNotNone(REGISTRY.get_sample_value("cac_llm_calls_total", {"agent": agent, "outcome": outcome}))

    def test_get_llm_attaches_handler(self):
        from ai_engine.config import get_llm
        from ai_engine.metrics import LLMMetricsHandler

        env = {"OPENAI_API_KEY": "sk-test-not-real", "AI_MODEL_VERIFY": "gpt-4o-mini"}
        with patch.dict(os.environ, env):
            llm = get_llm("verify")
        handlers = [cb for cb in (llm.callbacks or []) if isinstance(cb, LLMMetricsHandler)]
        self.assertEqual([h.agent for h in handlers], ["verify"])


class PipelineMetricsTests(unittest.TestCase):
    """stub 노드로 실제 LangGraph 경로를 돌려 단계 시간·실행 결과 지표를 확인한다."""

    def _load_graph(self, verify_passes_on: int | None, design_raises: bool = False):
        """verify_passes_on: 몇 번째 검증에서 통과할지(0=1회차). None이면 계속 실패."""
        # patch.dict 안에서 처음 import되면 블록 종료 시 sys.modules에서 지워져 재등록(DuplicateTimeseries) — 미리 로드
        import ai_engine.metrics  # noqa: F401
        import langgraph.graph  # noqa: F401 — 모듈 교체 중 재초기화 방지 (기존 test_pipeline_progress 패턴)

        def design(state):
            if design_raises:
                raise RuntimeError("설계 LLM 실패")
            return {"yaml_output": "architecture: {name: t}", "rag_context": "ctx"}

        def develop(state):
            return {"terraform_files": {"main.tf": ""}}

        def verify(state):
            retry = state.get("retry_count", 0)
            passed = verify_passes_on is not None and retry >= verify_passes_on
            # 실제 verify와 같은 규칙: 실패할 때만 retry_count +1
            return {"validation_passed": passed, "retry_count": retry + (0 if passed else 1),
                    "fix_target": "develop", "validation_report": {}}

        modules = {}
        for name, attr, fn in [
            ("ai_engine.agents.design.agent", "design_node", design),
            ("ai_engine.agents.develop.agent", "develop_node", develop),
            ("ai_engine.agents.verify.agent", "verify_node", verify),
            ("ai_engine.report", "generate_user_summary", lambda *a, **k: "summary"),
        ]:
            module = types.ModuleType(name)
            setattr(module, attr, fn)
            modules[name] = module
        spec = importlib.util.spec_from_file_location(
            "metrics_graph_test", Path(__file__).parent / "graph.py"
        )
        graph = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(graph)
        return graph, modules

    def test_first_pass_records_stages_and_result(self):
        graph, modules = self._load_graph(verify_passes_on=0)
        stages = ("design", "develop", "verify", "summary")
        before = {s: sample("cac_pipeline_stage_duration_seconds_count", stage=s) for s in stages}
        runs_before = sample("cac_pipeline_runs_total", result="passed", retries="0")
        total_before = sample("cac_pipeline_duration_seconds_count")
        with patch.dict(sys.modules, modules):
            graph.run_pipeline("req")
        for s in stages:
            self.assertEqual(sample("cac_pipeline_stage_duration_seconds_count", stage=s) - before[s], 1, s)
        self.assertEqual(sample("cac_pipeline_runs_total", result="passed", retries="0") - runs_before, 1)
        self.assertEqual(sample("cac_pipeline_duration_seconds_count") - total_before, 1)

    def test_retry_exhausted_counts_failed_with_retries(self):
        graph, modules = self._load_graph(verify_passes_on=None)
        retries = str(graph.MAX_HEAL_RETRIES + 1)
        verify_before = sample("cac_pipeline_stage_duration_seconds_count", stage="verify")
        before = sample("cac_pipeline_runs_total", result="failed", retries=retries)
        with patch.dict(sys.modules, modules):
            result = graph.run_pipeline("req")
        self.assertFalse(result["validation_passed"])
        self.assertEqual(sample("cac_pipeline_runs_total", result="failed", retries=retries) - before, 1)
        self.assertEqual(
            sample("cac_pipeline_stage_duration_seconds_count", stage="verify") - verify_before,
            graph.MAX_HEAL_RETRIES + 1,
        )

    def test_exception_counts_error_and_propagates(self):
        graph, modules = self._load_graph(verify_passes_on=0, design_raises=True)
        before = sample("cac_pipeline_runs_total", result="error", retries="-")
        design_before = sample("cac_pipeline_stage_duration_seconds_count", stage="design")
        total_before = sample("cac_pipeline_duration_seconds_count")
        with patch.dict(sys.modules, modules), self.assertRaises(RuntimeError):
            graph.run_pipeline("req")
        self.assertEqual(sample("cac_pipeline_runs_total", result="error", retries="-") - before, 1)
        # 실패한 단계와 전체 시간도 기록된다
        self.assertEqual(sample("cac_pipeline_stage_duration_seconds_count", stage="design") - design_before, 1)
        self.assertEqual(sample("cac_pipeline_duration_seconds_count") - total_before, 1)

    def test_run_labels_are_preinitialized(self):
        graph, _ = self._load_graph(verify_passes_on=0)
        for r in range(graph.MAX_HEAL_RETRIES + 1):
            self.assertIsNotNone(REGISTRY.get_sample_value("cac_pipeline_runs_total", {"result": "passed", "retries": str(r)}))
        self.assertIsNotNone(REGISTRY.get_sample_value(
            "cac_pipeline_runs_total", {"result": "failed", "retries": str(graph.MAX_HEAL_RETRIES + 1)}))
        self.assertIsNotNone(REGISTRY.get_sample_value("cac_pipeline_runs_total", {"result": "error", "retries": "-"}))


if __name__ == "__main__":
    unittest.main()
