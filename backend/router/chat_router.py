import asyncio
import json
import logging
import time
from typing import List, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from backend.database.config import get_db, SessionLocal
from backend.service.chat_stream import ChatStream
from backend.database.models import ChatGenerationJob, ChatHistory
from backend.service.chat_jobs import (
    release_job_slot,
    reserve_job_slot,
    submit_reserved_job,
)
from backend.schema.chat_schema import (
    ChatHistoryItemResponse,
    ChatGenerationJobResponse,
    ChatHistoryResponse,
    ChatRequest,
    ChatResponse,
)
from backend.service.design_service import design
from backend.service.diagram_service import generate_diagram
from backend.service import user_service

router = APIRouter(
    prefix="/api/chat",
)

# 로깅 설정 (에러 확인용)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _resolve_previous_turn(
    db: Session, conversation_id: int, current_user
) -> ChatHistory:
    """후속 턴 요청 시 이어갈 대화의 직전 턴을 찾고 접근 권한을 검사한다 (404 먼저 → 403)."""
    latest = (
        db.query(ChatHistory)
        .filter(ChatHistory.conversation_id == conversation_id)
        .order_by(ChatHistory.id.desc())
        .first()
    )
    if latest is None:
        raise HTTPException(status_code=404, detail="대화를 찾을 수 없습니다.")

    if latest.user_id is not None:
        if current_user is None or latest.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="이 대화를 이어갈 권한이 없습니다.")

    # 최신 턴에 설계 YAML이 없으면(레거시 데이터) 같은 대화에서 보유한 최신 턴으로 폴백
    if not latest.yaml_output:
        latest = (
            db.query(ChatHistory)
            .filter(
                ChatHistory.conversation_id == conversation_id,
                ChatHistory.yaml_output.isnot(None),
                ChatHistory.yaml_output != "",
            )
            .order_by(ChatHistory.id.desc())
            .first()
        )
    if latest is None or not latest.yaml_output:
        raise HTTPException(
            status_code=400,
            detail="이 대화는 이전 설계 정보가 없어 이어서 수정할 수 없습니다. 새 대화로 요청해 주세요.",
        )
    return latest


@router.post("/")
def handle_chat(
    req: ChatRequest,
    db: Session = Depends(get_db),
    current_user = Depends(user_service.get_current_user_optional)
)-> ChatResponse:
    previous_turn: Optional[ChatHistory] = None
    if req.conversation_id is not None:
        previous_turn = _resolve_previous_turn(db, req.conversation_id, current_user)

    design_result = design(
        req, previous_yaml=previous_turn.yaml_output if previous_turn else None
    )
    base64_image = generate_diagram(design_result.diagram_yaml)

    # 후속 턴은 대화 소유자를 그대로 상속 (한 대화 안에 소유자가 섞이지 않도록)
    if previous_turn is not None:
        user_id = previous_turn.user_id
    else:
        user_id = current_user.id if current_user else None

    chat_history = ChatHistory(
        user_id=user_id,
        conversation_id=req.conversation_id,
        requirements=req.requirements,
        response_message="성공적으로 생성되었습니다.",
        image_url=base64_image,
        terraform_code=design_result.terraform_files,
        validation_summary=design_result.validation_summary,
        cost_estimate=design_result.cost_estimate,
        yaml_output=design_result.yaml_output,
    )
    db.add(chat_history)
    db.flush()  # id 확보 (첫 턴의 conversation_id 백필용)
    if chat_history.conversation_id is None:
        chat_history.conversation_id = chat_history.id
    db.commit()
    db.refresh(chat_history)

    return {
        "status": "success",
        "chat_id": chat_history.id,
        "conversation_id": chat_history.conversation_id,
        "image_url": chat_history.image_url,
        "message": chat_history.response_message,
        "terraform_code": chat_history.terraform_code,
        "validation_summary": chat_history.validation_summary,
        "cost_estimate": chat_history.cost_estimate,
    }


@router.post("/stream")
async def stream_chat(
    req: ChatRequest,
    db: Session = Depends(get_db),
    current_user=Depends(user_service.get_current_user_optional),
):
    if not req.requirements.strip():
        raise HTTPException(status_code=400, detail="requirements가 비어 있습니다.")
    previous = (
        _resolve_previous_turn(db, req.conversation_id, current_user)
        if req.conversation_id is not None else None
    )
    previous_yaml = previous.yaml_output if previous else None
    user_id = previous.user_id if previous else (current_user.id if current_user else None)
    # 의존성으로 받은 DB 세션은 작업 스레드와 공유하지 않고 조회 트랜잭션을 종료한다.
    db.rollback()

    idempotency_key = req.request_id or str(uuid4())
    existing = (
        db.query(ChatGenerationJob)
        .filter(ChatGenerationJob.idempotency_key == idempotency_key)
        .first()
    )
    if existing is not None:
        if existing.user_id != user_id:
            raise HTTPException(status_code=403, detail="이 생성 작업을 조회할 권한이 없습니다.")
        if existing.requirements != req.requirements or existing.conversation_id != req.conversation_id:
            raise HTTPException(status_code=409, detail="같은 request_id로 다른 요청을 보낼 수 없습니다.")
        job_id = existing.id
        db.rollback()
        return StreamingResponse(
            _job_events(job_id), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    if not reserve_job_slot():
        raise HTTPException(
            status_code=429,
            detail="현재 생성 요청이 많습니다. 잠시 후 다시 시도해 주세요.",
            headers={"Retry-After": "10"},
        )

    job_id = str(uuid4())
    job = ChatGenerationJob(
        id=job_id,
        idempotency_key=idempotency_key,
        user_id=user_id,
        requirements=req.requirements,
        conversation_id=req.conversation_id,
        status="queued",
        stage="queued",
        message="생성 작업 대기 중",
    )
    try:
        db.add(job)
        db.commit()
    except IntegrityError:
        release_job_slot()
        db.rollback()
        existing = (
            db.query(ChatGenerationJob)
            .filter(ChatGenerationJob.idempotency_key == idempotency_key)
            .first()
        )
        if existing is None:
            raise HTTPException(status_code=503, detail="작업을 등록하지 못했습니다. 다시 시도해 주세요.")
        if existing.user_id != user_id:
            raise HTTPException(status_code=403, detail="이 생성 작업을 조회할 권한이 없습니다.")
        if existing.requirements != req.requirements or existing.conversation_id != req.conversation_id:
            raise HTTPException(status_code=409, detail="같은 request_id로 다른 요청을 보낼 수 없습니다.")
        job_id = existing.id
        db.rollback()
        return StreamingResponse(
            _job_events(job_id), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )
    except Exception:
        release_job_slot()
        db.rollback()
        raise

    stream = ChatStream()
    stream.emit("job", {"job_id": job_id})
    stream.progress("queued", "생성 작업 대기 중")

    def update_job(status: str, stage: str, message: str, error_status: int | None = None,
                   chat_id: int | None = None):
        with SessionLocal() as session:
            job_record = session.get(ChatGenerationJob, job_id)
            if job_record is None:
                return
            job_record.status = status
            job_record.stage = stage
            job_record.message = message
            job_record.error_status = error_status
            if chat_id is not None:
                job_record.chat_id = chat_id
            session.commit()

    def progress(stage: str, message: str):
        try:
            update_job("running", stage, message)
        except Exception:
            logger.exception("Failed to persist chat job progress")
        stream.progress(stage, message)

    def work():
        try:
            update_job("running", "design", "아키텍처 설계 중")
            result = design(req, previous_yaml=previous_yaml, on_progress=progress)
            progress("diagram", "다이어그램 생성 중")
            image = None
            warning = None
            try:
                image = generate_diagram(result.diagram_yaml)
            except Exception:
                logger.exception("Diagram generation failed")
                warning = "다이어그램 생성에 실패했습니다. AI 결과는 저장되었습니다."
            progress("save", "결과 저장 중")
            with SessionLocal() as session:
                chat = ChatHistory(
                    user_id=user_id, conversation_id=req.conversation_id,
                    requirements=req.requirements,
                    response_message=warning or "성공적으로 생성되었습니다.",
                    image_url=image, terraform_code=result.terraform_files,
                    validation_summary=result.validation_summary,
                    cost_estimate=result.cost_estimate, yaml_output=result.yaml_output,
                )
                session.add(chat)
                session.flush()
                if chat.conversation_id is None:
                    chat.conversation_id = chat.id
                payload = {"chat_id": chat.id, "conversation_id": chat.conversation_id,
                           "message": chat.response_message, "warning": warning,
                           "status": "success", "image_url": image,
                           "terraform_code": result.terraform_files,
                           "validation_summary": result.validation_summary,
                           "cost_estimate": result.cost_estimate}
                job_record = session.get(ChatGenerationJob, job_id)
                job_record.status = "completed"
                job_record.stage = "completed"
                job_record.message = "생성이 완료되었습니다."
                job_record.chat_id = chat.id
                session.commit()
            stream.emit("done", payload)
        except HTTPException as e:
            # design()이 변환한 400/502/504는 상태 코드와 한국어 detail을 그대로 전달한다
            # (프론트 toUserMessage()의 상태 코드 계약 유지)
            try:
                update_job("failed", "failed", str(e.detail), e.status_code)
            except Exception:
                logger.exception("Failed to update chat job status")
            stream.emit("error", {"status": e.status_code, "message": e.detail})
        except Exception as e:
            logger.exception("Streaming chat failed")
            try:
                update_job("failed", "failed", "요청 처리에 실패했습니다.", 500)
            except Exception:
                logger.exception("Failed to update chat job status")
            stream.emit("error", {"status": 500, "message": "요청 처리에 실패했습니다. 잠시 후 다시 시도해 주세요."})

    try:
        submit_reserved_job(work)
    except Exception:
        logger.exception("Failed to submit chat generation job")
        update_job("failed", "failed", "생성 작업을 시작하지 못했습니다.", 503)
        stream.emit("error", {"status": 503, "message": "생성 작업을 시작하지 못했습니다. 다시 시도해 주세요."})

    return StreamingResponse(stream.events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache, no-transform",
                                      "X-Accel-Buffering": "no"})


async def _job_events(job_id: str):
    """중복 요청은 DB에 저장된 진행 상태를 따라가며 기존 작업 결과를 돌려준다."""
    yield ": connected\n\n"
    yield f"event: job\ndata: {json.dumps({'job_id': job_id}, ensure_ascii=False)}\n\n"
    previous_state = None
    last_heartbeat = time.monotonic()
    while True:
        with SessionLocal() as session:
            job = session.get(ChatGenerationJob, job_id)
            if job is None:
                yield f"event: error\ndata: {json.dumps({'status': 404, 'message': '생성 작업을 찾을 수 없습니다.'}, ensure_ascii=False)}\n\n"
                return
            result = _chat_result(session.get(ChatHistory, job.chat_id)) if job.status == "completed" else None
            state = (job.status, job.stage, job.message, job.error_status, result)

        if (state[1], state[2]) != previous_state:
            previous_state = (state[1], state[2])
            if state[0] not in ("completed", "failed"):
                payload = {"job_id": job_id, "stage": state[1], "message": state[2]}
                yield f"event: progress\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        if state[0] == "completed":
            yield f"event: done\ndata: {json.dumps(state[4] or {}, ensure_ascii=False)}\n\n"
            return
        if state[0] == "failed":
            payload = {"status": state[3] or 500, "message": state[2]}
            yield f"event: error\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            return
        if time.monotonic() - last_heartbeat >= 15:
            yield ": heartbeat\n\n"
            last_heartbeat = time.monotonic()
        await asyncio.sleep(1)


@router.get("/jobs/{job_id}", response_model=ChatGenerationJobResponse)
def get_chat_generation_job(
    job_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(user_service.get_current_user_optional),
):
    job = db.query(ChatGenerationJob).filter(ChatGenerationJob.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="생성 작업을 찾을 수 없습니다.")
    if job.user_id is not None and (current_user is None or job.user_id != current_user.id):
        raise HTTPException(status_code=403, detail="이 생성 작업을 조회할 권한이 없습니다.")
    return _job_response(db, job)


@router.get("/jobs/by-request/{request_id}", response_model=ChatGenerationJobResponse)
def get_chat_generation_job_by_request(
    request_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(user_service.get_current_user_optional),
):
    job = (
        db.query(ChatGenerationJob)
        .filter(ChatGenerationJob.idempotency_key == request_id)
        .first()
    )
    if job is None:
        raise HTTPException(status_code=404, detail="생성 작업을 찾을 수 없습니다.")
    if job.user_id is not None and (current_user is None or job.user_id != current_user.id):
        raise HTTPException(status_code=403, detail="이 생성 작업을 조회할 권한이 없습니다.")
    return _job_response(db, job)


def _chat_result(chat: ChatHistory | None) -> dict | None:
    if chat is None:
        return None
    warning = chat.response_message if chat.response_message != "성공적으로 생성되었습니다." else None
    return {
        "chat_id": chat.id,
        "conversation_id": chat.conversation_id,
        "message": chat.response_message,
        "warning": warning,
        "status": "success",
        "image_url": chat.image_url,
        "terraform_code": chat.terraform_code,
        "validation_summary": chat.validation_summary,
        "cost_estimate": chat.cost_estimate,
    }


def _job_response(db: Session, job: ChatGenerationJob) -> dict:
    return {
        "id": job.id,
        "status": job.status,
        "stage": job.stage,
        "message": job.message,
        "chat_id": job.chat_id,
        "result": _chat_result(db.get(ChatHistory, job.chat_id)) if job.chat_id else None,
        "error_status": job.error_status,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


@router.get("/history", response_model=List[ChatHistoryItemResponse])
def get_chat_history(
    db: Session = Depends(get_db),
    current_user = Depends(user_service.get_current_user)
):
    # 대화 단위로 그룹핑: 첫 턴 행(대표 제목 = 첫 요구사항)을 최근 활동순으로 반환
    grouped = (
        db.query(
            func.min(ChatHistory.id).label("first_id"),
            func.max(ChatHistory.created_at).label("last_at"),
        )
        .filter(ChatHistory.user_id == current_user.id)
        .group_by(ChatHistory.conversation_id)
        .subquery()
    )
    return (
        db.query(ChatHistory)
        .join(grouped, ChatHistory.id == grouped.c.first_id)
        .order_by(grouped.c.last_at.desc())
        .all()
    )


@router.get("/conversation/{conversation_id}", response_model=List[ChatHistoryResponse])
def get_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user = Depends(user_service.get_current_user_optional)
):
    turns = (
        db.query(ChatHistory)
        .filter(ChatHistory.conversation_id == conversation_id)
        .order_by(ChatHistory.id.asc())
        .all()
    )
    if not turns:
        raise HTTPException(status_code=404, detail="대화를 찾을 수 없습니다.")

    # 소유권 검사 (대화 내 모든 턴은 동일 user_id — 게스트 대화는 기존 단건 조회와 동일하게 공개)
    if turns[0].user_id is not None:
        if current_user is None or turns[0].user_id != current_user.id:
            raise HTTPException(status_code=403, detail="이 대화 내역을 조회할 권한이 없습니다.")

    return turns


@router.get("/{chat_id}", response_model=ChatHistoryResponse)
def get_chat_detail(
    chat_id: int,
    db: Session = Depends(get_db),
    current_user = Depends(user_service.get_current_user_optional)
):
    chat = db.query(ChatHistory).filter(ChatHistory.id == chat_id).first()
    if chat is None:
        raise HTTPException(status_code=404, detail="채팅 이력을 찾을 수 없습니다.")
        
    # 만약 소유주가 지정되어 있는 채팅인데, 현재 로그인된 유저와 다르다면 조회 금지
    if chat.user_id is not None:
        if current_user is None or chat.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="이 채팅 내역을 조회할 권한이 없습니다.")
            
    return chat
