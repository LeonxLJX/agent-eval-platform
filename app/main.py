"""FastAPI 入口。

启动行为：
1. 读 env（无密钥 -> judge/agent 自动 mock）；
2. 加载 rubric（rubric_hash 参与 judge_version）；
3. 建审计存储（无 DB -> 内存）；
4. SEED_DEMO_DATA=true 且库里为空时装载 data/*.jsonl 演示数据。

红线：本进程只向 agent 的只读 endpoint 与 judge 的 LLM endpoint 发请求，
不存在任何下单/撤单/转账/资金写调用（见 scripts/verify_readonly.py）。
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.deps import build_container, set_container
from app.api.eval_router import router as eval_router
from app.core.config import get_settings
from app.core.errors import EvalPlatformError
from app.core.logging import configure_logging, get_trace_id, set_trace_id
from app.store.seed import seed_demo_data


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    container = build_container(settings)
    set_container(container)

    if settings.seed_demo_data and not container.store.list_samples():
        stats = seed_demo_data(container.store, settings.data_dir)
        container.audit.emit("boot.seed_demo", **stats)

    app.state.container = container
    container.audit.emit(
        "boot",
        env=settings.env,
        judge_mode="mock" if settings.judge_mock_mode else "live",
        agent_mode="mock" if settings.agent_mock_mode else "live",
        judge_version=container.judge.judge_version,
        rubric_hash=container.rubric.rubric_hash,
    )
    try:
        yield
    finally:
        await container.aclose()
        set_container(None)


app = FastAPI(
    title="Agent Eval Platform",
    version="0.1.0",
    description="交易所旁路质量中台：AI Agent 自动打分 + LLM-as-Judge 校准 + 上线门禁",
    lifespan=lifespan,
)
app.include_router(eval_router)


@app.middleware("http")
async def trace_middleware(request: Request, call_next):
    tid = set_trace_id(request.headers.get("X-Trace-Id"))
    response = await call_next(request)
    response.headers["X-Trace-Id"] = tid
    return response


@app.exception_handler(EvalPlatformError)
async def eval_error_handler(_: Request, exc: EvalPlatformError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.http_status,
        content={"code": exc.code, "message": str(exc), "trace_id": get_trace_id()},
    )


@app.get("/health")
async def health() -> dict[str, object]:
    container = app.state.container if hasattr(app.state, "container") else None
    if container is None:
        return {"status": "starting", "trace_id": get_trace_id()}
    settings = container.settings
    return {
        "status": "ok",
        "trace_id": get_trace_id(),
        "env": settings.env,
        "judge_version": container.judge.judge_version,
        "judge_mode": "mock" if settings.judge_mock_mode else "live",
        "agent_mode": "mock" if settings.agent_mock_mode else "live",
        "rubric_hash": container.rubric.rubric_hash,
        "samples": len(container.store.list_samples()),
    }
