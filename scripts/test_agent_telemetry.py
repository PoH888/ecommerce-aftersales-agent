import asyncio
import json
from copy import copy
from decimal import Decimal
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, format_trace_id

from app.agent import persistent_turn, telemetry
from app.agent.conversation_store import InMemoryConversationStore
from app.agent.model_client import ModelTimeoutError, ModelUsage
from app.agent.question_routing import ROUTING_TOOL_NAME
from app.agent.tools import execute_tool
from app.agent.tracing import ModelCallTrace, TurnTrace
from app.config import Settings
from app.data.loader import load_demo_data
from app.services import hybrid_search
from scripts.summarize_agent_traces import call_cost


_PRIVATE_TEXT = "synthetic-private-input-for-telemetry"


@pytest.fixture
def exporter(monkeypatch):
    memory = InMemorySpanExporter()
    monkeypatch.setenv("AGENT_TRACING", "console")
    monkeypatch.setattr(telemetry, "ConsoleSpanExporter", lambda: memory)
    telemetry.setup_tracing()
    try:
        yield memory
    finally:
        telemetry.shutdown_tracing()


@pytest.mark.parametrize("scenario", ("success", "retry", "timeout"))
def test_persisted_turn_exports_closed_span(monkeypatch, exporter, scenario):
    settings = Settings(
        _env_file=None, model_name="mock", model_base_url="https://example.invalid/v1",
        model_api_key="mock-placeholder",
    )
    store = InMemoryConversationStore()
    conversation = store.create(current_user_id="synthetic-user")
    snapshot = copy(conversation)
    trace = TurnTrace.start("mock", "test")
    finish = AsyncMock(return_value=True)
    monkeypatch.setattr(persistent_turn, "begin_conversation_turn", AsyncMock(return_value=snapshot))
    monkeypatch.setattr(persistent_turn, "load_conversation", AsyncMock(return_value=snapshot))
    monkeypatch.setattr(persistent_turn, "finish_conversation_turn", finish)
    attempted = 0

    def respond(request):
        nonlocal attempted
        attempted += 1
        if scenario == "timeout":
            raise httpx.ReadTimeout(_PRIVATE_TEXT, request=request)
        route = "UNKNOWN" if scenario == "retry" and attempted == 1 else "OUT_OF_SCOPE"
        return httpx.Response(200, json={
            "model": "mock",
            "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "mock-route", "type": "function", "function": {
                        "name": ROUTING_TOOL_NAME,
                        "arguments": json.dumps({"route": route, "action": "NONE", "reply": "售后服务"}),
                    },
                }],
            }}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        })

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await persistent_turn.run_persistent_conversation_turn(
                client, settings, _PRIVATE_TEXT, session_factory=None, store=store,
                conversation_id=conversation.conversation_id, current_user_id=conversation.user_id,
                demo_data=load_demo_data(), trace=trace, client_message_id=uuid4(),
            )

    if scenario == "timeout":
        with pytest.raises(ModelTimeoutError):
            asyncio.run(run())
    else:
        assert asyncio.run(run()) == "售后服务"

    spans = exporter.get_finished_spans()
    root, = [span for span in spans if span.name == "agent.turn"]
    routing, = [span for span in spans if span.name == "agent.route"]
    models = [span for span in spans if span.name == "model.request"]
    assert root.attributes["agent.run_id"] == trace.turn_id
    assert trace.trace_id == format_trace_id(root.context.trace_id)
    assert finish.await_count == 1
    assert finish.call_args.kwargs["trace"].trace_id == trace.trace_id
    assert routing.parent.span_id == root.context.span_id
    assert all(span.parent.span_id == routing.context.span_id for span in models)
    assert all(_PRIVATE_TEXT not in span.to_json() for span in spans)
    assert len(models) == (2 if scenario == "retry" else 1)
    if scenario == "timeout":
        assert root.status.status_code == models[0].status.status_code == StatusCode.ERROR
        assert root.attributes["agent.timeout"] and models[0].attributes["agent.timeout"]
    else:
        assert root.attributes["agent.execution_status"] == "SUCCEEDED"
        assert models[-1].attributes["gen_ai.usage.input_tokens"] == 12
        assert sum(event.name == "model.retry" for event in routing.events) == (scenario == "retry")


def test_rag_trace_keeps_only_safe_fields(monkeypatch, exporter):
    monkeypatch.setattr(
        hybrid_search, "rank_vector_candidates",
        lambda query, candidates, **kwargs: [(chunk, 0.9) for chunk in candidates[:3]],
    )
    query = "退货流程" + _PRIVATE_TEXT
    result = asyncio.run(execute_tool(
        "search_policy", {"query": query, "business_type": "RETURN"},
        current_user_id=_PRIVATE_TEXT, demo_data=load_demo_data(),
    ))
    assert result["ok"]
    spans = {span.name: span for span in exporter.get_finished_spans()}
    tool = spans["tool.search_policy"]
    retrieval = spans["rag.retrieve"]
    assert json.loads(tool.attributes["langfuse.observation.input"])["fields"]["query"] == {
        "type": "str", "length": len(query),
    }
    assert retrieval.attributes["rag.hit_count"] == len(result["data"]["matches"])
    assert retrieval.parent.span_id == tool.context.span_id
    for stage in ("rag.select", "rag.bm25", "rag.vector", "rag.rrf"):
        assert spans[stage].parent.span_id == retrieval.context.span_id
    assert all(_PRIVATE_TEXT not in span.to_json() for span in spans.values())


def test_read_archived_planning_trace():
    trace = TurnTrace.start("mock", "test")
    trace.finish()
    payload = trace.model_dump(mode="json")
    payload["business_action"] = "PLAN_TASK"

    restored = TurnTrace.model_validate_json(json.dumps(payload))

    assert restored.business_action == "PLAN_TASK" and restored.status == "SUCCEEDED"


def test_pricing_preserves_unknown_usage_or_price():
    call = ModelCallTrace(
        call_number=1, status="SUCCEEDED", duration_ms=1.0, model="mock",
        usage=ModelUsage(input_tokens=10, output_tokens=4),
    )
    rates = {"mock": (Decimal("1"), Decimal("2"))}
    assert call_cost(call, rates) == Decimal("0.000018")
    assert call_cost(call, {}) is None
    assert call_cost(call.model_copy(update={"usage": None}), rates) is None
