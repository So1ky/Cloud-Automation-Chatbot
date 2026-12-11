"""backend /metrics 엔드포인트 — 실제 모델 호출·lifespan(마이그레이션·워밍업) 없이 검증."""
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient


class MetricsEndpointTests(unittest.TestCase):
    def test_metrics_exposes_pipeline_and_llm_series(self):
        with patch.dict(os.environ, {"SECRET_KEY": os.environ.get("SECRET_KEY", "metrics-test-secret")}):
            from backend.main import app
        # with 문 없이 생성 → lifespan 미실행
        response = TestClient(app).get("/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/plain"))
        body = response.text
        self.assertIn('cac_llm_calls_total{agent="design",outcome="error"}', body)
        self.assertIn("cac_pipeline_stage_duration_seconds_bucket", body)
        self.assertIn('cac_pipeline_runs_total{result="error",retries="-"}', body)

    def test_metrics_is_not_redirected(self):
        with patch.dict(os.environ, {"SECRET_KEY": os.environ.get("SECRET_KEY", "metrics-test-secret")}):
            from backend.main import app
        response = TestClient(app).get("/metrics", follow_redirects=False)
        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
