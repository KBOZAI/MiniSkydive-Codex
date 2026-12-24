"""Timed single-key input. No OS events are posted by these tests."""
import asyncio
import sys
from unittest.mock import AsyncMock, Mock, call

import pytest

from skydive_agent.actions import executor
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.types import ActionCommand


@pytest.fixture
def quartz(monkeypatch):
    q = Mock()
    q.CGEventCreateKeyboardEvent.side_effect = lambda src, code, down: (code, down)
    kit = Mock()
    front = kit.NSWorkspace.sharedWorkspace.return_value.frontmostApplication.return_value
    front.processIdentifier.return_value = 123
    monkeypatch.setitem(sys.modules, "Quartz", q)
    monkeypatch.setitem(sys.modules, "AppKit", kit)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(executor, "check_macos_permissions", lambda: {"quartz_available": True, "accessibility": True})
    return q


def test_hold_one_key_for_requested_duration(quartz, monkeypatch):
    cmd = parse_action_line("hold S 700")
    assert cmd.args == {"key": "s", "ms": 700}
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    assert asyncio.run(executor.MacOSExecutor().execute(cmd, None)).ok
    sleep.assert_awaited_once_with(0.7)
    assert quartz.CGEventPostToPid.call_args_list == [call(123, (1, True)), call(123, (1, False))]


def test_cancel_releases_direction_key(quartz):
    async def run():
        cmd = parse_action_line("hold left 2000")
        task = asyncio.create_task(executor.MacOSExecutor().execute(cmd, None))
        await asyncio.sleep(0)
        quartz.CGEventPostToPid.assert_called_once_with(123, (123, True))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert quartz.CGEventPostToPid.call_args_list[-1] == call(123, (123, False))

    asyncio.run(run())


def test_reject_invalid_holds_before_keydown(quartz):
    for line in ("hold s", "hold s -1", "hold s 0", "hold s 2001", "hold cmd 20", "hold cmd+q 100",
                 "hold s 20 w", '{"verb":"hold","key":"s","ms":true}'):
        assert parse_action_line(line) is None
    cmd = ActionCommand(verb="hold", args={"key": "q", "ms": 100, "keys": ["cmd"]}, raw="")
    assert not asyncio.run(executor.MacOSExecutor().execute(cmd, None)).ok
    quartz.CGEventPostToPid.assert_not_called()
