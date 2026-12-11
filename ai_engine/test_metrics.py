"""실제 모델 호출 없이 Prometheus 지표 계측을 검증한다 (실행: .venv/bin/python -m unittest ai_engine.test_metrics -v)."""
import os
import unittest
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


if __name__ == "__main__":
    unittest.main()
