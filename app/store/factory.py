"""存储工厂：配了 AUDIT_DB_URL 就用 SQLAlchemy，否则退回进程内实现（demo 可跑）。"""

from __future__ import annotations

import logging

from app.core.config import Settings
from app.store.base import AuditStore
from app.store.memory import MemoryAuditStore

logger = logging.getLogger("agent_eval.store")


def build_store(settings: Settings) -> AuditStore:
    if settings.audit_db_url:
        try:
            from app.store.sql import SqlAuditStore

            logger.info("audit store: sqlalchemy")
            return SqlAuditStore(settings.audit_db_url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("AUDIT_DB_URL 不可用，退回内存审计存储：%s", exc)
    return MemoryAuditStore()
