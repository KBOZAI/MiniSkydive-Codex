"""Exercise the actual app-server wire boundary without a login or network."""
import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.llm.realtime_bridge import resolve_realtime_provider


class AppServer:
    def __init__(self, auth="chatgpt", isolated=True):
        self.auth = auth
        self.isolated = isolated
        self.stdin = self
        self.stdout = asyncio.StreamReader()
        self.requests = []
        self.returncode = None

    async def drain(self):
        pass

    def write(self, raw):
        message = json.loads(raw)
        self.requests.append(message)
        method = message["method"]
        if method == "initialized":
            return
        result = {
            "account/read": {"requiresOpenaiAuth": True, "account": {"type": self.auth}},
            "thread/start": {"thread": {"id": "t"}, "isolatedDynamicTools": self.isolated,
                             "modelProvider": "openai"},
            "turn/start": {"turn": {"id": "a"}},
        }.get(method, {})
        self.stdout.feed_data(json.dumps({"id": message["id"], "result": result}).encode() + b"\n")

        if method == "turn/start":
            if message["params"]["input"][0]["text"] == "Verify":
                self.event("item/agentMessage/delta", delta='{"task_completed":true}')
                self.finish()
            else:
                self.event("item/agentMessage/delta", delta="click 1 2\n")

    def event(self, method, **params):
        params.update(threadId="t", turnId="a")
        self.stdout.feed_data(json.dumps({"method": method, "params": params}).encode() + b"\n")

    def finish(self):
        self.event("turn/completed", turn={"id": "a", "status": "completed"})

    def terminate(self):
        self.returncode = 0
        self.stdout.feed_eof()

    async def communicate(self):
        pass


SYSTEM = {"role": "system", "content": "Desktop instructions"}
GOAL = {"role": "user", "content": [{"type": "text", "text": "Click"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,YQ=="}}]}


def client(monkeypatch, server):
    monkeypatch.setattr("skydive_agent.llm.codex._executable", lambda: "codex")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=server))
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    cfg = LLMConfig(dialect="codex", base_url="wss://api.openai.com/v1/realtime", timeout_s=2)
    assert cfg.api_key() is None and resolve_realtime_provider(cfg) is None
    def no_http(request):
        pytest.fail("Subscription mode attempted an HTTP provider")
    return UnifiedDualModeLLM(cfg, http_client=httpx.AsyncClient(transport=httpx.MockTransport(no_http)))


def test_codex_stream_and_incremental_review(monkeypatch):
    async def run():
        server = AppServer()
        llm = client(monkeypatch, server)
        assert await llm.detect_max_model_len() is None
        llm.codex.prewarm(SYSTEM["content"])
        stream = llm.stream_fast_action([SYSTEM, GOAL])
        assert await anext(stream) == "click 1 2\n"  # delivered before turn/completed
        server.finish()
        assert [chunk async for chunk in stream] == []
        review = {"role": "user", "content": "Verify"}
        result = await llm.reflect_low_thinking([SYSTEM, GOAL, {"role": "assistant", "content": "click 1 2"}, review])
        assert json.loads(result.content)["task_completed"]
        turns = [r["params"] for r in server.requests if r["method"] == "turn/start"]
        assert turns[0]["input"][1]["type"] == "image"
        assert turns[1]["input"] == [{"type": "text", "text": "Verify"}]
        assert sum(r["method"] == "thread/start" for r in server.requests) == 1
        assert "OPENAI_API_KEY" not in asyncio.create_subprocess_exec.call_args.kwargs["env"]
        await llm.aclose()
        assert server.returncode == 0
    asyncio.run(run())


@pytest.mark.parametrize("auth,isolated", [("apiKey", True), ("chatgpt", False)])
def test_no_frames_without_subscription_and_tool_isolation(monkeypatch, auth, isolated):
    async def run():
        server = AppServer(auth, isolated)
        llm = client(monkeypatch, server)
        with pytest.raises(RuntimeError, match="ChatGPT|isolation"):
            await anext(llm.stream_fast_action([SYSTEM, GOAL]))
        assert not any(r["method"] == "turn/start" for r in server.requests)
        assert server.returncode == 0
    asyncio.run(run())


def test_codex_interruption_drops_old_thread_not_login(monkeypatch):
    async def run():
        server = AppServer()
        llm = client(monkeypatch, server)
        first = llm.stream_fast_action([SYSTEM, GOAL])
        await anext(first)
        await first.aclose()
        assert server.requests[-1]["method"] == "turn/interrupt"
        second = llm.stream_fast_action([SYSTEM, GOAL])
        assert await anext(second) == "click 1 2\n"
        server.finish()
        assert [chunk async for chunk in second] == []
        methods = [r["method"] for r in server.requests]
        assert methods.count("account/read") == 1
        assert methods.count("thread/start") == 2 and "thread/unsubscribe" in methods
        await llm.aclose()
    asyncio.run(run())


def test_codex_releases_only_complete_command_before_accounting(monkeypatch):
    async def run():
        server = AppServer()
        llm = client(monkeypatch, server)
        stream = llm.stream_fast_action([SYSTEM, GOAL])
        assert await anext(stream) == "click 1 2\n"
        server.event("item/agentMessage/delta", delta="click 34 5")
        assert await anext(stream) == "click 34 5"
        server.event("item/agentMessage/delta", delta="67")
        server.event("item/completed", item={"type": "agentMessage", "text": "click 1 2\nclick 34 567"})
        assert await anext(stream) == "67"
        assert await anext(stream) == "\n"
        server.finish()
        assert [chunk async for chunk in stream] == []
        await llm.aclose()
    asyncio.run(run())
