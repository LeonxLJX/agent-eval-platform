"""审计日志：每条外部调用都带 trace_id，JSON-lines 落盘，只追加不覆盖。

设计要点：
- trace_id 用 contextvar 传递，HTTP 请求进来由中间件生成；
- 日志行是可被数仓/审计库直接消费的结构化 JSON；
- 写盘用追加模式 + 进程内锁，不做任何“原地修改”。
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="-")

_std_logger = logging.getLogger("agent_eval.audit")


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def set_trace_id(trace_id: str | None = None) -> str:
    tid = trace_id or new_trace_id()
    _trace_id.set(tid)
    return tid


def get_trace_id() -> str:
    return _trace_id.get()


def configure_logging(level: str = "INFO") -> None:
    if _std_logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    _std_logger.addHandler(handler)
    _std_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    _std_logger.propagate = False


class AuditLogger:
    """只追加的审计日志写入器。"""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "trace_id": get_trace_id(),
            "event": event,
        }
        record.update(fields)
        line = json.dumps(record, ensure_ascii=False, default=str, sort_keys=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        _std_logger.info(line)
        return record

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as fh:
            return [json.loads(l) for l in fh if l.strip()]
