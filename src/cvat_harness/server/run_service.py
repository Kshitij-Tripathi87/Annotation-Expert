"""Service container wiring DB, auth, queue, object store, model registry, writeback, and orchestrator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .agent_loop import AgentLoop, GatewayPlannerBackend, RuleBasedPlannerBackend
from .auth import TokenAuthenticator
from .db import SaaSDatabase
from .events import EventLog
from .model_gateway import ModelGateway
from .model_registry import ModelRegistry
from .object_store import ObjectStore
from .orchestrator import Orchestrator
from .queue import WorkQueue
from .secrets import SecretProvider
from .specialists import build_default_dispatcher
from .tool_dispatcher import ToolDispatcher
from .writeback import WritebackService


@dataclass
class HostedService:
    db: SaaSDatabase
    auth: TokenAuthenticator
    queue: WorkQueue
    events: EventLog
    object_store: ObjectStore
    model_registry: ModelRegistry
    model_gateway: ModelGateway
    secrets: SecretProvider
    adapter: Any | None
    writeback: WritebackService
    orchestrator: Orchestrator
    dispatcher: ToolDispatcher | None = None
    agent_loop: AgentLoop | None = None


def build_hosted_service(
    *,
    db: SaaSDatabase,
    auth: TokenAuthenticator,
    queue: WorkQueue,
    object_store: ObjectStore,
    model_registry: ModelRegistry,
    secrets: SecretProvider,
    adapter: Any | None = None,
    adapter_resolver=None,
    model_gateway: ModelGateway | None = None,
    dispatcher: ToolDispatcher | None = None,
    agent_loop: AgentLoop | None = None,
) -> HostedService:
    db.create_all()
    events = EventLog(db)
    gateway = model_gateway or ModelGateway(model_registry, secrets=secrets)
    writeback = WritebackService(db, adapter, adapter_resolver=adapter_resolver)
    orchestrator = Orchestrator(db, queue, events, writeback, model_gateway=gateway)
    active_dispatcher = dispatcher or build_default_dispatcher()
    active_loop = agent_loop or AgentLoop(
        active_dispatcher,
        GatewayPlannerBackend(gateway, fallback=RuleBasedPlannerBackend()),
    )
    return HostedService(
        db=db,
        auth=auth,
        queue=queue,
        events=events,
        object_store=object_store,
        model_registry=model_registry,
        model_gateway=gateway,
        secrets=secrets,
        adapter=adapter,
        writeback=writeback,
        orchestrator=orchestrator,
        dispatcher=active_dispatcher,
        agent_loop=active_loop,
    )
