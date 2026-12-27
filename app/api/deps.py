"""依赖容器：进程内单例（api / 脚本 / 测试都从这里取同样的组件）。"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from app.core.config import Settings, get_settings
from app.core.logging import AuditLogger
from app.domain.rubric import RubricSpec
from app.services.agent_client import AgentClient
from app.services.bias_probe import BiasProbe
from app.services.judge_client import JudgeClient, build_rubric
from app.store.base import AuditStore
from app.store.factory import build_store


@dataclass
class Container:
    settings: Settings
    store: AuditStore
    rubric: RubricSpec
    audit: AuditLogger
    http: httpx.AsyncClient
    agent: AgentClient
    judge: JudgeClient
    bias_probe: BiasProbe

    async def aclose(self) -> None:
        await self.judge.aclose()


def build_container(settings: Settings | None = None) -> Container:
    settings = settings or get_settings()
    audit = AuditLogger(settings.audit_log_path)
    store = build_store(settings)
    rubric = build_rubric(settings)
    http = httpx.AsyncClient()
    agent = AgentClient(settings, http=http, audit=audit)
    judge = JudgeClient(settings, rubric, http=http, audit=audit)
    bias = BiasProbe(judge, settings)
    return Container(
        settings=settings,
        store=store,
        rubric=rubric,
        audit=audit,
        http=http,
        agent=agent,
        judge=judge,
        bias_probe=bias,
    )


_container: Container | None = None


def get_container() -> Container:
    global _container
    if _container is None:
        _container = build_container()
    return _container


def set_container(container: Container | None) -> None:
    global _container
    _container = container
