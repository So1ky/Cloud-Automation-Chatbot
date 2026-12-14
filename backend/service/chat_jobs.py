"""채팅 생성 작업 수와 대기열 크기를 프로세스 단위로 제한한다."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from typing import Callable


def _read_limit(name: str, default: int, minimum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name}은 정수여야 합니다.") from exc
    if value < minimum:
        raise RuntimeError(f"{name}은 {minimum} 이상이어야 합니다.")
    return value


MAX_WORKERS = _read_limit("CHAT_MAX_CONCURRENT_JOBS", 2, 1)
MAX_QUEUED_JOBS = _read_limit("CHAT_MAX_QUEUED_JOBS", 4, 0)
_capacity = BoundedSemaphore(MAX_WORKERS + MAX_QUEUED_JOBS)
_executor = ThreadPoolExecutor(
    max_workers=MAX_WORKERS,
    thread_name_prefix="chat-generation",
)


def reserve_job_slot() -> bool:
    """실행 또는 대기 슬롯이 남아 있으면 비차단 방식으로 확보한다."""
    return _capacity.acquire(blocking=False)


def submit_reserved_job(work: Callable[[], None]) -> None:
    """이미 확보한 슬롯을 사용해 작업을 제출하고 종료 시 슬롯을 반환한다."""
    def run():
        try:
            work()
        finally:
            _capacity.release()

    try:
        _executor.submit(run)
    except Exception:
        _capacity.release()
        raise


def release_job_slot() -> None:
    """작업 저장이나 제출이 실패해 실행 전 확보한 슬롯을 반환한다."""
    _capacity.release()
