"""작업 한도, request_id 중복 방지, SSE 연결 종료 후 작업 복구 테스트."""

import asyncio
import importlib
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


class ChatJobLimitTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        stub = types.ModuleType("backend.service.design_service")
        stub.design = lambda *args, **kwargs: None
        with patch.dict(sys.modules, {"backend.service.design_service": stub}), patch.dict(
            os.environ, {"SECRET_KEY": "chat-job-test-secret-not-for-production"}
        ):
            self.router = importlib.import_module("backend.router.chat_router")

        from backend.database.config import Base, get_db
        from backend.database.models import ChatGenerationJob, ChatHistory

        self.base = Base
        self.job_model = ChatGenerationJob
        self.chat_model = ChatHistory
        database_url = os.getenv("CHAT_TEST_DATABASE_URL")
        self.temp_db = None
        if database_url:
            self.engine = create_engine(database_url, pool_pre_ping=True)
        else:
            self.temp_db = tempfile.TemporaryDirectory()
            self.engine = create_engine(
                f"sqlite:///{self.temp_db.name}/chat_jobs_test.db",
                connect_args={"check_same_thread": False},
            )
        Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        self.app = FastAPI()
        self.app.include_router(self.router.router)

        def db():
            with self.sessions() as session:
                yield session

        self.app.dependency_overrides[get_db] = db
        self.app.dependency_overrides[
            self.router.user_service.get_current_user_optional
        ] = lambda: None

    async def asyncTearDown(self):
        self.base.metadata.drop_all(self.engine)
        self.engine.dispose()
        if self.temp_db is not None:
            self.temp_db.cleanup()

    def design_result(self):
        return SimpleNamespace(
            terraform_files={"main.tf": "resource {}"},
            validation_summary="검증 완료",
            cost_estimate=None,
            diagram_yaml="diagram",
            yaml_output="architecture: {}",
        )

    async def post(self, payload):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        ) as client:
            return await client.post("/api/chat/stream", json=payload)

    def count_rows(self, model):
        with self.sessions() as session:
            return session.query(model).count()

    async def test_queue_capacity_rejects_the_next_request_without_creating_a_job(self):
        from backend.service import chat_jobs

        capacity = chat_jobs.MAX_WORKERS + chat_jobs.MAX_QUEUED_JOBS
        held_slots = [chat_jobs.reserve_job_slot() for _ in range(capacity)]
        try:
            self.assertTrue(all(held_slots))
            self.assertFalse(chat_jobs.reserve_job_slot())
        finally:
            for _ in held_slots:
                chat_jobs.release_job_slot()

        with patch.object(self.router, "reserve_job_slot", return_value=False):
            response = await self.post(
                {"requirements": "용량 초과 확인", "request_id": "capacity-test"}
            )

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers.get("retry-after"), "10")
        self.assertEqual(self.count_rows(self.job_model), 0)
        self.assertEqual(self.count_rows(self.chat_model), 0)

    async def test_same_request_id_reuses_the_existing_job_and_result(self):
        design_calls = 0

        def design(req, previous_yaml=None, on_progress=None):
            nonlocal design_calls
            design_calls += 1
            on_progress("design", "아키텍처 설계 중")
            return self.design_result()

        with patch.object(self.router, "design", design), patch.object(
            self.router, "generate_diagram", lambda _: "image-data"
        ), patch.object(self.router, "SessionLocal", self.sessions):
            payload = {"requirements": "중복 요청 확인", "request_id": "same-request"}
            first = await self.post(payload)
            second = await self.post(payload)
            changed_payload = {
                "requirements": "다른 내용",
                "request_id": "same-request",
            }
            conflict = await self.post(changed_payload)

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertIn("event: done", first.text)
        self.assertIn("event: done", second.text)
        self.assertEqual(design_calls, 1)
        self.assertEqual(self.count_rows(self.job_model), 1)
        self.assertEqual(self.count_rows(self.chat_model), 1)
        self.assertEqual(conflict.status_code, 409)

        first_result = json.loads(first.text.split("event: done\ndata: ", 1)[1].strip())
        second_result = json.loads(second.text.split("event: done\ndata: ", 1)[1].strip())
        self.assertEqual(first_result["chat_id"], second_result["chat_id"])
        self.assertEqual(second_result["terraform_code"], {"main.tf": "resource {}"})

    async def test_disconnected_stream_can_recover_completed_result_by_request_id(self):
        started = threading.Event()
        continue_work = threading.Event()

        def design(req, previous_yaml=None, on_progress=None):
            started.set()
            if not continue_work.wait(timeout=5):
                raise TimeoutError("test did not release generation")
            on_progress("design", "아키텍처 설계 중")
            return self.design_result()

        request_id = "disconnect-recovery"
        request = self.router.ChatRequest(
            requirements="연결 중단 후 결과 복구", request_id=request_id
        )

        with patch.object(self.router, "design", design), patch.object(
            self.router, "generate_diagram", lambda _: "image-data"
        ), patch.object(self.router, "SessionLocal", self.sessions):
            first_db = self.sessions()
            first_response = await self.router.stream_chat(request, first_db, None)
            self.assertIsInstance(first_response, StreamingResponse)
            self.assertEqual(await anext(first_response.body_iterator), ": connected\n\n")
            await first_response.body_iterator.aclose()
            first_db.close()

            self.assertTrue(await asyncio.to_thread(started.wait, 2))

            retry_db = self.sessions()
            retry_response = await self.router.stream_chat(request, retry_db, None)
            self.assertIsInstance(retry_response, StreamingResponse)
            retry_events = asyncio.create_task(
                self.collect_events(retry_response.body_iterator)
            )
            await asyncio.sleep(0.05)
            continue_work.set()

            events = await asyncio.wait_for(retry_events, timeout=5)
            retry_db.close()

            status_db = self.sessions()
            status = self.router.get_chat_generation_job_by_request(
                request_id, status_db, None
            )
            status_db.close()

        self.assertIn("event: done", events)
        status_payload = status
        self.assertEqual(status_payload["status"], "completed")
        self.assertIsNotNone(status_payload["result"])
        self.assertEqual(
            status_payload["result"]["terraform_code"], {"main.tf": "resource {}"}
        )
        self.assertEqual(self.count_rows(self.job_model), 1)
        self.assertEqual(self.count_rows(self.chat_model), 1)

    @staticmethod
    async def collect_events(body_iterator):
        return "".join([chunk async for chunk in body_iterator])


if __name__ == "__main__":
    unittest.main()
