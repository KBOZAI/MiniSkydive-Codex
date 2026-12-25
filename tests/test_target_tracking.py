import asyncio
from io import BytesIO

from PIL import Image, ImageDraw

from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent.target_tracking import _relocation, repeat_limit
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult, ScreenFrame


def frame(*xs, color="#18be72"):
    im = Image.new("RGB", (360, 200), "#172234")
    for x in xs:
        ImageDraw.Draw(im).ellipse((x-12, 38, x+12, 62), fill=color)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return ScreenFrame(buf.getvalue(), *im.size, mime_type="image/png")


def test_must_be_a_single_moving_target_with_explicit_limit():
    assert repeat_limit("请单击每次新出现的绿色圆点，连续点击6次") == 6
    assert repeat_limit("Click each new dot") == 0
    assert repeat_limit("Click a button 8 times") == 0
    assert repeat_limit("Do not click each new circle 7 times") == 0
    assert repeat_limit("Click each new dot 4 times, stop when a warning appears") == 0
    src = frame(60)
    assert _relocation(src, frame(215), 60, 50) == (215, 50)
    for other in (frame(), frame(60), frame(60, 120), frame(130, 230), frame(210, color="red")):
        assert _relocation(src, other, 60, 50) is None


def test_local_steps_respect_count_and_return_control_to_codex(tmp_path):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.llm.dialect = "codex"
    cfg.agent.dry_run = False
    cfg.agent.device_target = "macos"
    cfg.agent.post_action_settle_ms = 0
    points = [50, 170, 270, 90, 310]
    clicks, calls = [], []

    class Model:
        last_ttft_ms = 10
        last_usage = {}

        async def stream_fast_action(self, messages):
            calls.append(len(clicks))
            if len(calls) == 1:
                yield "wait 50"
            elif len(clicks) < 2:
                yield f"click {points[len(clicks)]} 50"
            else:
                assert "2 additional clicks" in str(messages[-1])
                yield 'done "finished"'

        async def reflect_low_thinking(self, messages):
            return LLMCallResult(content='{"task_completed":true,"should_continue":false,"next_action_plan":""}',
                                 elapsed_ms=1.0)

    async def act(cmd, screen):
        if cmd.verb == "click":
            clicks.append(cmd.args["x"])
            runtime.push_live_stream_update(frame=frame(points[len(clicks)]), change_ratio=0.02)
        return ActionResult(command=cmd)

    runtime = SkyDiveRuntime(cfg, llm=Model(), asr=MockASR(), executor=CallbackExecutor(act),
                             fresh_frame_provider=lambda seq: frame(points[len(clicks)]),
                             history=HistoryStore(tmp_path, session_id="moving"))
    result = asyncio.run(runtime.submit_text("Click each new circle 4 times"))
    assert result["status"] == "completed"
    assert calls == [0, 0, 1, 4]
    assert clicks == points[:4]
    assert len(result["steps"]) == 6


def test_second_click_progress_is_local():
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.agent.target_tracking import changed_at_click

    click = parse_action_line("click 100 50")
    before = frame(100)
    assert changed_at_click(before, frame(100, color="red"), click)
    assert not changed_at_click(before, frame(100, 250), click)


def test_motion_observation_and_ordinary_wait_use_fresh_pixels(tmp_path):
    from skydive_agent.actions.parser import parse_action_line

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        captures = iter([frame(120), frame(140), None, frame(180)])
        async def grab(seq):
            return next(captures)
        rt = SkyDiveRuntime(cfg, llm=None, asr=MockASR(), fresh_frame_provider=grab,
                            history=HistoryStore(tmp_path, session_id="observe"))
        try:
            cmd = parse_action_line("observe 1000")
            assert cmd.verb == "wait" and cmd.args["motion"]
            await rt._observe_motion(cmd.args["ms"])
            assert len(rt._live_stream_frames) == 2
            await rt._observe_motion(500, until_changed=frame(100))
            assert [f.jpeg_bytes for f in rt._live_stream_frames] == [frame(180).jpeg_bytes]
            # A newer changed screen arrived during inference. No pull is left.
            before = frame(180)
            changed = frame(280)
            rt.push_live_stream_update(frame=changed)
            await rt._observe_motion(500, until_changed=before)
            assert rt._live_stream_frames == [changed]
            rt._live_speech_event.set()
            await rt._observe_motion(300)
        finally:
            await rt.aclose()
    asyncio.run(run())
