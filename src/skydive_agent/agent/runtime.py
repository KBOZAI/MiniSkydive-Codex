"""7x24 always-on streaming runtime with:
a) No-CoT fast streaming model -> actions execute IMMEDIATELY line-by-line while tokens are still streaming.
b) Post-action low-thinking model -> strict JSON deciding `task_completed`, `should_continue`, and `next_action_plan`.
c) Shared 32K KV-cache memory (immutable system prompt + append-only timestamped screenshots/actions)
   + persistent `history.txt` & `frames/` archive.
"""
from __future__ import annotations

import asyncio
import inspect
import io
import time
from typing import Any, Awaitable, Callable

from PIL import Image, ImageDraw

from ..actions.bash_tool import parse_bash_directive, run_safe_bash
from ..actions.browser_load import wait_for_browser_content
from ..actions.executor import (
    ActionExecutor,
    DryRunExecutor,
    MacOSExecutor,
    capture_macos_screen,
    capture_platform_screen,
    check_macos_permissions,
    check_platform_permissions,
    make_platform_executor,
    normalize_device_target,
)
from ..actions.parser import LineActionParser, match_instant_clear, match_instant_partial_prep, parse_action_line
from ..audio.asr import FastASR, make_asr
from ..audio.vad import StreamingVAD, make_vad
from ..config import AppConfig
from ..context.history_store import HistoryStore, parse_recall_directive
from ..context.memory import SharedKVCacheMemory32K
from ..llm.client import DualModeLLM, UnifiedDualModeLLM
from ..types import ActionCommand, ActionResult, EngineEvent, ReflectionDecision, ScreenFrame, format_ts
from .ink import closed_ink, pad_text_ellipse
from .prompts import build_system_prompt
from .reflector import PostActionReflector
from .target_tracking import TargetTracker, changed_at_click, repeat_limit

EventCallback = Callable[[EngineEvent], Awaitable[None] | None]
_OVERLAY_VERBS = frozenset({"pen", "marker", "label", "caption", "clear"})
_EARLY_PARTIAL_SAFE_VERBS = _OVERLAY_VERBS | frozenset({
    "say", "open_app", "open_url", "move", "click", "double_click", "scroll", "wait", "noop",
})
_FAST_OUTPUT = (
    "Emit exactly one GUI command, or stream the full sequence of screen overlay lines followed by done, "
    'or reply with `say "..."` + `done` (never output `noop` to a direct user request). No thinking or prose.'
)
_MAC_OUTPUT = (
    "When tracking an object through movement or swaps, use `observe 2400` to collect a chronological "
    "sequence locally in ONE step (300–3000 ms). Follow the target between frames. Prefer this to repeated "
    "waits or moving the pointer to watch. For short reaction windows, act immediately. "
    "For continuous keyboard control use `hold KEY MS` (one letter, digit, arrow or space for 1–2000 ms, "
    "then automatically release). Choose duration for the distance. A press is only a tap. "
    'Browser commands: for a prepared blank Edge/Chrome tab, start directly with '
    '`browser_search "Edge" "query"` (Bing, Google on Chrome) or `browser_url "Edge" "https://..."` '
    'for an already verified URL. Each activates the named browser, checks the address bar and submits once. '
    'Include the requested file type in document searches and prefer the original source. '
    'Use `browser_find "short exact text"` such as a section number to locate content in the current document. '
    'To circle content inside a PDF first activate Draw, then use one unstyled `ellipse CX CY RX RY` '
    'with padding around all the content. No overlay, separate drags or held mouse buttons. '
    "Guarded form entry is available. For a visible form, stream ALL independent entries now, "
    "up to 8 command lines. For each empty text field emit `click X Y` then `type \"value\"` on the next line. "
    "Click directly on the center of each required unchecked radio or checkbox, not its label. "
    "Stop BEFORE any button, navigation, or submission. Inspect the next screenshot first. "
    "For all other actions: " + _FAST_OUTPUT
)
_FOLLOW_OUTPUT = (
    "For a requested drag following a bright card moving horizontally, use `follow X Y MS` "
    "at its current content center for 100–5000 ms. It reacquires, presses, tracks locally, "
    "then releases. End before a target change. Prefer this to separate mouse_down/move turns. "
)


class SkyDiveRuntime:
    def __init__(
        self,
        cfg: AppConfig | None = None,
        *,
        llm: DualModeLLM | None = None,
        asr: FastASR | None = None,
        executor: ActionExecutor | None = None,
        history: HistoryStore | None = None,
        frame_provider: Callable[[int], ScreenFrame] | None = None,
        fresh_frame_provider: Callable[[int], ScreenFrame | Awaitable[ScreenFrame] | None] | None = None,
    ):
        self.cfg = cfg or AppConfig()
        if history is not None:
            self.history: HistoryStore = history
        elif self.cfg.context.persistent_desktop_memory:
            self.history = HistoryStore(
                self.cfg.context.runs_dir,
                session_id=self.cfg.context.desktop_memory_id,
                include_legacy_sessions=True,
            )
        else:
            self.history = HistoryStore(self.cfg.context.runs_dir)
        self._owns_llm = llm is None
        self._owns_asr = asr is None
        self.llm: DualModeLLM = llm or UnifiedDualModeLLM(self.cfg.llm, session_id=self.history.session_id)
        self.asr: FastASR = asr or make_asr(self.cfg.asr)
        self._custom_executor = executor is not None
        self.executor: ActionExecutor = executor or self._build_default_executor()
        self.vad: StreamingVAD = make_vad(self.cfg.vad)
        self.memory = SharedKVCacheMemory32K(build_system_prompt(self._resolved_target()), self.cfg.context)
        self.reflector = PostActionReflector(self.llm)
        self._frame_provider = frame_provider
        self._fresh_frame_provider = fresh_frame_provider

        self._latest_frame: ScreenFrame | None = None
        self._initial_frame_recorded: bool = False
        self._frame_seq: int = getattr(self.history, "last_frame_seq", 0)
        if self.cfg.context.restore_recent_memory and hasattr(self.history, "build_startup_digest"):
            digest = self.history.build_startup_digest()
            if digest:
                self.memory.append_user(digest, frame=None, tag="prior_memory_digest")
                self.memory.append_assistant(
                    "Understood — prior persistent computer memory loaded.",
                    tag="prior_memory_ack",
                )
        self._subscribers: set[asyncio.Queue[EngineEvent]] = set()
        self._callbacks: list[EventCallback] = []

        self._active_task: asyncio.Task[dict[str, Any]] | None = None
        self._prefill_task: asyncio.Task[None] | None = None
        self._server_len_checked: bool = False
        self._current_goal: str | None = None
        self._state: str = "idle"
        self._cancel_event = asyncio.Event()
        self._resume_event = asyncio.Event()
        self._resume_event.set()  # set = running; cleared = soft-paused while user is speaking
        self._last_reflection: ReflectionDecision | None = None
        self._started_at = time.time()
        self._tasks_processed = 0
        self._user_request_count = 0
        self._active_watch_items: list[str] = []
        self.last_action_finished_at: float = 0.0
        self._pending_partial_text: str | None = None
        self._partial_requeue_task: asyncio.Task[Any] | None = None
        self._early_instant_history: set[str] = set()
        self._last_visual_seq_seen: int = -1
        self._live_stream_notes: list[str] = []
        self._live_stream_frames: list[ScreenFrame] = []
        self._live_stream_event = asyncio.Event()
        self._live_speech_event = asyncio.Event()

    @property
    def session_id(self) -> str:
        return self.history.session_id

    @property
    def is_idle(self) -> bool:
        return self._state == "idle" and (self._active_task is None or self._active_task.done())

    @staticmethod
    def _annotate_pointer_marker(
        frame: ScreenFrame | None,
        step_results: list[ActionResult],
        *,
        coord_space: str = "pixel",
    ) -> tuple[ScreenFrame | None, tuple[int, int] | None]:
        """Show pointer position only. In-app ink must come from the real captured pixels."""
        if frame is None:
            return None, None
        pt: tuple[int, int] | None = None
        for r in reversed(step_results):
            v = r.command.verb.lower()
            a = r.command.args
            if v in ("click", "double_click", "right_click", "move", "scroll") and "x" in a and "y" in a:
                pt = (int(a["x"]), int(a["y"]))
                break
            if v == "drag" and "x2" in a and "y2" in a:
                pt = (int(a["x2"]), int(a["y2"]))
                break
        if pt is None:
            return frame, None
        try:
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as raw_im:
                im = raw_im.convert("RGB")
                w, h = im.size
                draw = ImageDraw.Draw(im)

                def _map_xy(x: float, y: float) -> tuple[float, float]:
                    if coord_space == "pixel":
                        return (max(0.0, min(float(w - 1), float(x))), max(0.0, min(float(h - 1), float(y))))
                    return (
                        max(0.0, min(1000.0, float(x))) / 1000.0 * max(1, w - 1),
                        max(0.0, min(1000.0, float(y))) / 1000.0 * max(1, h - 1),
                    )

                cx_i, cy_i = int(round(_map_xy(pt[0], pt[1])[0])), int(round(_map_xy(pt[0], pt[1])[1]))
                rad = 14
                draw.ellipse((cx_i - rad - 1, cy_i - rad - 1, cx_i + rad + 1, cy_i + rad + 1), outline=(255, 255, 255), width=2)
                draw.ellipse((cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad), outline=(255, 32, 32), width=3)
                draw.line((cx_i - rad - 7, cy_i, cx_i + rad + 7, cy_i), fill=(255, 32, 32), width=2)
                draw.line((cx_i, cy_i - rad - 7, cx_i, cy_i + rad + 7), fill=(255, 32, 32), width=2)
                draw.ellipse((cx_i - 3, cy_i - 3, cx_i + 3, cy_i + 3), fill=(255, 32, 32))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=65)
                return ScreenFrame(
                    jpeg_bytes=buf.getvalue(),
                    width=w,
                    height=h,
                    seq=frame.seq,
                    ts=frame.ts,
                    mime_type="image/jpeg",
                ), pt
        except Exception:
            return frame, pt

    @staticmethod
    def _downscale_frame(frame: ScreenFrame, max_edge: int, jpeg_quality: int = 65) -> ScreenFrame:
        if max_edge <= 0 or max(frame.width, frame.height) <= max_edge:
            return frame
        try:
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
                im = im.convert("RGB")
                w, h = im.size
                if max(w, h) <= max_edge:
                    return frame
                scale = max_edge / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=jpeg_quality)
                return ScreenFrame(
                    jpeg_bytes=buf.getvalue(),
                    width=im.width,
                    height=im.height,
                    seq=frame.seq,
                    ts=frame.ts,
                    mime_type="image/jpeg",
                )
        except Exception:
            return frame

    # ----------------------------------------------------------------- events
    def subscribe(self) -> asyncio.Queue[EngineEvent]:
        q: asyncio.Queue[EngineEvent] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[EngineEvent]) -> None:
        self._subscribers.discard(q)

    def on_event(self, cb: EventCallback) -> None:
        self._callbacks.append(cb)

    async def _emit(self, kind: str, **data: Any) -> None:
        ev = EngineEvent(kind, data)  # type: ignore[arg-type]
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(ev)
        for cb in list(self._callbacks):
            r = cb(ev)
            if asyncio.iscoroutine(r):
                await r

    # ------------------------------------------------------------------ state
    def status(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "uptime_s": round(time.time() - self._started_at, 1),
            "session_id": self.history.session_id,
            "history_file": str(self.history.history_path),
            "current_goal": self._current_goal,
            "tasks_processed": self._tasks_processed,
            "has_frame": self._latest_frame is not None,
            "frame_seq": self._frame_seq,
            "dialect": self.cfg.llm.dialect,
            "model": self.cfg.llm.model,
            "llm_base_url": self.cfg.llm.base_url,
            "vad_backend": self.vad.backend_name,
            "asr_mode": self.cfg.asr.mode,
            "asr_endpoint": self.cfg.asr.endpoint,
            "asr_model": self.cfg.asr.model,
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "device_target": normalize_device_target(self.cfg.agent.device_target),
            "executor": type(self.executor).__name__,
            "permissions": self._check_permissions(),
            "context": self.memory.stats(),
            "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
        }

    def _resolved_target(self) -> str:
        return normalize_device_target(self.cfg.agent.device_target)

    def sync_target_prompt(self) -> bool:
        """Keep Message 0 aligned with the active resolved device target."""
        return self.memory.set_system_prompt(build_system_prompt(self._resolved_target()))

    def _build_default_executor(self) -> ActionExecutor:
        if self.cfg.agent.dry_run:
            return DryRunExecutor()
        target = self._resolved_target()
        if target == "macos":
            return MacOSExecutor(coord_space=self.cfg.agent.coord_space)
        return make_platform_executor(
            target=target,
            dry_run=False,
            coord_space=self.cfg.agent.coord_space,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    def _check_permissions(self) -> dict[str, Any]:
        target = self._resolved_target()
        if target == "macos":
            return check_macos_permissions()
        return check_platform_permissions(
            target=target,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    def _capture_native_screen(self, *, max_edge: int, jpeg_quality: int, seq: int) -> ScreenFrame:
        target = self._resolved_target()
        if target == "macos":
            return capture_macos_screen(max_edge=max_edge, jpeg_quality=jpeg_quality, seq=seq)
        return capture_platform_screen(
            target=target,
            max_edge=max_edge,
            jpeg_quality=jpeg_quality,
            seq=seq,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    @property
    def latest_frame(self) -> ScreenFrame | None:
        return self._latest_frame

    def set_mode(self, *, dry_run: bool | None = None, auto_capture_screen: bool | None = None) -> dict[str, Any]:
        if dry_run is not None:
            self.cfg.agent.dry_run = bool(dry_run)
            if not self._custom_executor:
                self.executor = self._build_default_executor()
        if auto_capture_screen is not None:
            self.cfg.agent.auto_capture_screen = bool(auto_capture_screen)
        return {
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "executor": type(self.executor).__name__,
        }

    def capture_now(self, label: str = "manual_capture") -> ScreenFrame:
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
        else:
            self._frame_seq += 1
            f = self._capture_native_screen(
                max_edge=self.cfg.agent.watch_max_edge,
                jpeg_quality=self.cfg.agent.jpeg_quality,
                seq=self._frame_seq,
            )
        saved = self.history.save_frame(f, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _notify_frame_sync(self, frame: ScreenFrame, label: str) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(
                self._emit(
                    "frame.captured",
                    seq=frame.seq,
                    width=frame.width,
                    height=frame.height,
                    label=label,
                    saved_path=frame.saved_path,
                )
            )
        except RuntimeError:
            pass

    def update_frame(
        self,
        jpeg_bytes: bytes,
        width: int,
        height: int,
        *,
        mime_type: str = "image/jpeg",
        label: str = "screen",
    ) -> ScreenFrame:
        self._frame_seq += 1
        raw_frame = ScreenFrame(
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height,
            seq=self._frame_seq,
            mime_type=mime_type,
        )
        saved = self.history.save_frame(raw_frame, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _capture_if_enabled(self, label: str) -> ScreenFrame | None:
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
            saved = self.history.save_frame(f, label=label)
            self._latest_frame = saved
            self._notify_frame_sync(saved, label)
            return saved
        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = self._capture_native_screen(
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved
            except Exception:
                return self._latest_frame
        return self._latest_frame

    def _store_captured_frame(self, frame: ScreenFrame, label: str) -> ScreenFrame:
        """Sequence, archive, and publish a frame obtained from a pull/fresh capture source."""
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=frame.jpeg_bytes,
            width=frame.width,
            height=frame.height,
            seq=self._frame_seq,
            ts=frame.ts,
            mime_type=frame.mime_type,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    async def _stream_feedback(self, label: str, finished_at: float, settle: float) -> ScreenFrame | None:
        """Use changed frames arriving during Codex turn completion or the UI settling interval."""
        earliest = finished_at + min(0.09, settle)
        deadline = finished_at + settle
        while not self._live_speech_event.is_set():
            now = time.time()
            if self._live_stream_frames:
                latest = self._live_stream_frames[-1]
                if latest.ts >= earliest and now - latest.ts < 0.25:
                    self._live_stream_frames.clear()
                    print(f"[SCREEN] Stream feedback ({label})", flush=True)
                    return self._store_captured_frame(latest, label)
            if now >= deadline:
                break
            self._live_stream_event.clear()
            try:
                await asyncio.wait_for(self._live_stream_event.wait(), timeout=deadline - now)
            except TimeoutError:
                break
        return None

    async def _observe_motion(self, ms: int, *, until_changed: ScreenFrame | None = None) -> None:
        """Sample a trajectory, or wake on a changed screen without returning stale frames."""
        end = time.monotonic() + ms / 1000
        # The screen may have changed while Codex was generating the wait command.
        # Only an ordinary wait can use that update. An explicit observe needs a trajectory.
        if until_changed and self._live_stream_frames:
            latest = self._live_stream_frames[-1]
            if (latest.ts > until_changed.ts and time.time() - latest.ts < 0.25
                    and self._visual_diff_ratio(until_changed.jpeg_bytes, latest.jpeg_bytes) >= .003):
                self._live_stream_frames[:] = [latest]
                return
        while not self._cancel_event.is_set() and not self._live_speech_event.is_set():
            left = end - time.monotonic()
            if left <= 0 or not self._resume_event.is_set():
                break
            try:
                async with asyncio.timeout(left):
                    frame = await self._fresh_frame_provider(self._frame_seq + 1)
            except TimeoutError:
                break
            if not frame:
                break
            if until_changed:
                # A normal wait asks for current state. Old frames queued during inference
                # can already be seconds out of date by the time the action arrives.
                self._live_stream_frames.clear()
            if not self._live_stream_frames or self._live_stream_frames[-1].ts < frame.ts:
                self.push_live_stream_update(frame=frame)
            if until_changed and self._visual_diff_ratio(until_changed.jpeg_bytes, frame.jpeg_bytes) >= .003:
                break
            try:
                await asyncio.wait_for(self._live_speech_event.wait(), min(.14, max(0, end - time.monotonic())))
            except TimeoutError:
                pass

    async def _capture_post_action_frame(
        self,
        label: str,
        *,
        fresh_after: float,
    ) -> tuple[ScreenFrame | None, bool]:
        """Obtain a post-action confirmation frame that is guaranteed to postdate `fresh_after`.

        The streaming ScreenCaptureKit path can lag behind an action by up to ~2s (emission throttle,
        change-gated emit, heartbeat), and cached "latest frame" providers keep returning pre-action
        bytes/seq. Pulling a fresh frame (on-demand app capture, or waiting for a frame with a newer
        timestamp) prevents the model from verifying a toggle action against an old screenshot.
        Returns `(frame, is_fresh)` where `is_fresh=False` marks a timeout fallback.
        """
        if self._fresh_frame_provider is not None:
            try:
                cand = self._fresh_frame_provider(self._frame_seq + 1)
                if inspect.isawaitable(cand):
                    cand = await cand
                if cand is not None and cand.ts > fresh_after:
                    return self._store_captured_frame(cand, label), True
            except Exception as exc:
                print(f"[SCREEN] Fresh post-action capture failed ({label}): {exc}", flush=True)

        if self._frame_provider is not None:
            timeout_s = max(0.0, self.cfg.agent.post_action_fresh_timeout_ms / 1000.0)
            deadline = time.monotonic() + timeout_s
            last: ScreenFrame | None = None
            while True:
                try:
                    cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                except Exception:
                    cand = None
                if cand is not None:
                    last = cand
                    if cand.ts > fresh_after:
                        return self._store_captured_frame(cand, label), True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(0.04, remaining))
            if last is not None:
                return self._store_captured_frame(last, label), False

        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = await asyncio.to_thread(
                    self._capture_native_screen,
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved, True
            except Exception:
                return self._latest_frame, False
        return self._latest_frame, True

    # ----------------------------------------------------------------- intake
    async def feed_audio_pcm(self, pcm16: bytes, sample_rate: int | None = None) -> list[dict[str, Any]]:
        rate = sample_rate or self.cfg.vad.sample_rate
        triggered: list[dict[str, Any]] = []
        for ev in self.vad.feed(pcm16):
            if ev.kind == "speech_start":
                await self._emit("vad.speech_start", duration_ms=round(ev.duration_ms, 1), prob=ev.speech_prob)
            elif ev.kind == "speech_end":
                await self._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
                try:
                    asr_ev = await self.asr.transcribe(ev.pcm, rate)
                except Exception as exc:
                    await self._emit("error", stage="asr", message=f"ASR failed ({self.cfg.asr.endpoint}): {exc}")
                    continue
                await self._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
                if asr_ev.text.strip():
                    info = await self.submit_text(asr_ev.text, source="voice", wait=False)
                    triggered.append({"text": asr_ev.text, **info})
        return triggered

    async def flush_audio(self, sample_rate: int | None = None) -> list[dict[str, Any]]:
        rate = sample_rate or self.cfg.vad.sample_rate
        triggered: list[dict[str, Any]] = []
        for ev in self.vad.flush():
            if ev.kind == "speech_end":
                await self._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
                try:
                    asr_ev = await self.asr.transcribe(ev.pcm, rate)
                except Exception as exc:
                    await self._emit("error", stage="asr", message=f"ASR failed ({self.cfg.asr.endpoint}): {exc}")
                    continue
                await self._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
                if asr_ev.text.strip():
                    info = await self.submit_text(asr_ev.text, source="voice", wait=False)
                    triggered.append({"text": asr_ev.text, **info})
        return triggered

    def set_soft_pause(self, paused: bool) -> None:
        """Pause/resume action dispatch immediately when user starts speaking (barge-in) without losing KV cache."""
        if paused:
            self._resume_event.clear()
        else:
            self._resume_event.set()

    def _drop_queued_partial(self) -> None:
        """Forget a queued partial and cancel its re-submission if that has not started a run yet."""
        self._pending_partial_text = None
        task = self._partial_requeue_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def stop_current(self, reason: str = "user_stop") -> None:
        self._cancel_event.set()
        self._resume_event.set()  # unblock any paused worker so cancellation finishes immediately
        self._drop_queued_partial()
        task = self._active_task
        if task is not None and not task.done():
            self._state = "stopping"
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._active_task = None
        self._current_goal = None
        if reason in ("user_esc", "user_stop") or reason.startswith("nack:"):
            self._active_watch_items.clear()
        self._state = "idle"
        self._cancel_event.clear()
        self.last_action_finished_at = time.monotonic()
        if reason in ("user_esc", "user_stop") or reason.startswith("nack:"):
            self.memory.append_user(
                f"[USER STOPPED TASK ({reason})] The user explicitly cancelled the previous task. Do NOT resume, retry, or repeat it.",
                frame=None,
                tag="user_cancelled_notice",
            )
            self.memory.append_assistant("Understood — stopped and will not resume the cancelled task.", tag="user_cancelled_ack")
        await self._emit("task.stopped", reason=reason)

    async def submit_text(
        self,
        text: str,
        *,
        source: str = "text",
        wait: bool = True,
    ) -> dict[str, Any]:
        goal = text.strip()
        if not goal:
            raise ValueError("empty input text")

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        if self._active_task is not None and not self._active_task.done():
            await self.stop_current(reason="superseded_by_new_input")

        self._cancel_event.clear()
        self._resume_event.set()
        self._drop_queued_partial()
        self._early_instant_history.clear()
        self._live_stream_notes.clear()
        self._live_stream_frames.clear()
        self._live_stream_event.clear()
        self._live_speech_event.clear()
        self._current_goal = goal
        self._state = "running"
        self.history.log_user_input(goal, source=source)
        await self._emit("input.accepted", source=source, text=goal)
        self._active_task = asyncio.create_task(self._run_goal(goal, source=source))
        if wait:
            return await self._active_task
        return {"status": "started", "goal": goal, "source": source}

    async def submit_partial_speech(
        self,
        partial_text: str,
        *,
        wait: bool = False,
        allow_instant_match: bool = True,
    ) -> dict[str, Any]:
        """Speculatively run 1 safe preparatory action while the user is still speaking.

        1) Zero-LLM instant fast-path for unambiguous overlay clears and app/site opens.
        2) Otherwise runs a fast LLM speculative step (reusing fresh cached frame to avoid re-upload).
        3) If an earlier LLM partial is still running, queues the newest partial instead of dropping it.
        """
        text = partial_text.strip()
        if not self.cfg.agent.early_action_on_partial or not text:
            return {"status": "skipped", "reason": "disabled_or_empty"}

        # 1. Immediate overlay clear or app/site open.
        instant_cmd = (
            match_instant_partial_prep(text, target=self._resolved_target())
            if allow_instant_match
            else None
        )
        if instant_cmd is not None:
            sig = instant_cmd.raw.lower()
            if sig in self._early_instant_history:
                reason = "already_cleared" if instant_cmd.verb == "clear" else "already_opened"
                return {"status": "early_noop", "partial": text, "reason": reason}
            self._early_instant_history.add(sig)
            self._pending_partial_text = None
            if self._active_task is not None and not self._active_task.done() and self._state == "early_acting":
                await self.stop_current(reason="superseded_by_instant_partial")
            self.history.log_user_input(text, source="voice_partial")
            await self._emit("action.emit", step=1, raw=instant_cmd.raw, verb=instant_cmd.verb, args=instant_cmd.args)
            res = await self.executor.execute(instant_cmd, self._latest_frame)
            await self._emit("action.result", step=1, **res.to_dict())
            self.history.log_actions(1, instant_cmd.raw, [res])
            evicted = self.memory.append_user(
                f"[MODE: FAST_ACTION]\nTrigger: partial_speech (instant action)\n"
                f"Partial user speech: {text}",
                frame=None,
                tag="fast_partial_instant",
            )
            if evicted:
                st = self.memory.stats()
                self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
            self.memory.append_assistant(instant_cmd.raw, tag="fast_partial_instant_reply")
            self.last_action_finished_at = time.monotonic()
            print(f"[EARLY INSTANT] {res.elapsed_ms:.1f}ms -> {instant_cmd.raw}", flush=True)
            return {"status": "early_acted", "partial": text, "instant": True, "actions": [res.to_dict()]}

        # 2. If an earlier LLM partial is still in-flight, queue the newest partial so it fires right after
        if self._state == "early_acting" and self._active_task is not None and not self._active_task.done():
            self._pending_partial_text = text
            return {"status": "queued", "partial": text}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        if self._active_task is not None and not self._active_task.done():
            await self.stop_current(reason="superseded_by_partial_speech")

        self._cancel_event.clear()
        self._resume_event.set()
        self._pending_partial_text = None
        self._current_goal = f"[partial] {text}"
        self._state = "early_acting"
        self.history.log_user_input(text, source="voice_partial")
        self._active_task = asyncio.create_task(
            self._run_goal(text, source="voice_partial", early_partial=True)
        )
        if wait:
            return await self._active_task
        return {"status": "early_started", "partial": text}

    def _ingest_live_frame(self, frame: ScreenFrame, *, label: str) -> ScreenFrame:
        """Downscale, deduplicate, sequence, and archive a live stream frame consistently."""
        compact = self._downscale_frame(frame, self.cfg.agent.watch_max_edge)
        if self._latest_frame is not None and compact.jpeg_bytes == self._latest_frame.jpeg_bytes:
            return self._latest_frame
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=compact.jpeg_bytes,
            width=compact.width,
            height=compact.height,
            seq=self._frame_seq,
            ts=compact.ts,
            mime_type=compact.mime_type,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        return saved

    def _drain_live_frames(self, *, label: str, min_ts: float | None = None) -> list[ScreenFrame]:
        """Archive and return all distinct queued live frames in chronological order."""
        if not self._live_stream_frames:
            return []
        raw_list = list(self._live_stream_frames)
        self._live_stream_frames.clear()
        if min_ts is not None:
            raw_list = [raw for raw in raw_list if raw.ts >= min_ts]
        archived: list[ScreenFrame] = []
        for raw in raw_list:
            prev_seq = self._frame_seq
            saved = self._ingest_live_frame(raw, label=label)
            if saved.seq != prev_seq or not archived:
                if not archived or saved.seq != archived[-1].seq:
                    archived.append(saved)
        return archived

    @classmethod
    def _sample_motion_frames(
        cls,
        frames: list[ScreenFrame],
        max_frames: int = 5,
    ) -> tuple[ScreenFrame | None, list[ScreenFrame]]:
        """Select up to `max_frames` chronological frames (`primary`, `extras`) for temporal motion grounding.

        Intermediate trajectory frames are compacted to 768px max-edge to minimize token overhead while
        keeping the final live frame at full resolution for exact pixel coordinate grounding.
        """
        if not frames:
            return None, []
        if len(frames) == 1 or max_frames <= 1:
            return frames[-1], []
        if len(frames) <= max_frames:
            picked = list(frames)
        else:
            indices = [round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)]
            seen: set[int] = set()
            picked = []
            for idx in indices:
                if idx not in seen:
                    seen.add(idx)
                    picked.append(frames[idx])
        # Compact intermediate trajectory frames to 640px max-edge (~4x fewer tokens & bytes)
        # while keeping the final live frame at full resolution for exact pixel coordinate grounding.
        compacted: list[ScreenFrame] = []
        for fr in picked[:-1]:
            c = cls._downscale_frame(fr, 640, jpeg_quality=50)
            compacted.append(
                ScreenFrame(
                    jpeg_bytes=c.jpeg_bytes,
                    width=c.width,
                    height=c.height,
                    seq=fr.seq,
                    ts=fr.ts,
                    mime_type=c.mime_type,
                    saved_path=fr.saved_path,
                )
            )
        compacted.append(picked[-1])
        return compacted[0], compacted[1:]

    def push_live_stream_update(
        self,
        *,
        speech: str | None = None,
        frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
    ) -> None:
        """Feed live incremental speech or visual screen changes directly into an active inference loop."""
        updated = False
        if speech and speech.strip():
            self._live_stream_notes.append(f"Live partial speech: {speech.strip()}")
            self._live_speech_event.set()
            updated = True
        if frame is not None:
            if not self._live_stream_frames or frame.jpeg_bytes != self._live_stream_frames[-1].jpeg_bytes:
                self._live_stream_frames.append(frame)
                if len(self._live_stream_frames) > 24:
                    self._live_stream_frames = self._live_stream_frames[-24:]
            if change_ratio > 0:
                self._live_stream_notes.append(f"Live screen changed ({change_ratio * 100:.1f}%, seq={frame.seq})")
            updated = True
        if len(self._live_stream_notes) > 8:
            self._live_stream_notes = self._live_stream_notes[-8:]
        if updated:
            self._live_stream_event.set()

    async def submit_screen_watch(
        self,
        frame: ScreenFrame,
        *,
        change_ratio: float = 0.0,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Proactively inspect a significant screen change ONLY when idle and user is silent."""
        if not self.is_idle or self.vad.in_speech:
            return {"status": "skipped", "reason": "busy_or_speaking"}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None

        self._cancel_event.clear()
        self._resume_event.set()
        self._current_goal = "[proactive screen watch]"
        self._state = "watching"
        self._active_task = asyncio.create_task(
            self._run_goal(
                "Observe screen change and assist proactively only if needed",
                source="screen_watch",
                proactive_watch=True,
                watch_frame=frame,
                change_ratio=change_ratio,
            )
        )
        if wait:
            return await self._active_task
        return {"status": "watching", "change_ratio": round(change_ratio, 4)}

    def _schedule_background_prefill(self) -> None:
        """After model output finishes & window rolled over, warm-prefill the new compacted prefix in background."""
        if not self.cfg.context.prefill_on_rollover or not self.memory.needs_prefill:
            return
        if self.cfg.llm.uses_codex or not hasattr(self.llm, "prefill_cache"):
            return
        if self._prefill_task is not None and not self._prefill_task.done():
            return

        async def _run_prefill() -> None:
            try:
                msgs = self.memory.messages()
                elapsed_ms = await self.llm.prefill_cache(msgs)  # type: ignore[attr-defined]
                self.memory.mark_prefilled(elapsed_ms)
                st = self.memory.stats()
                print(
                    f"[PREFILL] Warmed rolled-over prefix ({st['estimated_tokens']} est tokens, "
                    f"epoch={st['prefix_epoch']}) in {elapsed_ms:.1f}ms",
                    flush=True,
                )
                await self._emit("context.prefilled", elapsed_ms=round(elapsed_ms, 1), **st)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[PREFILL WARN] {exc}", flush=True)

        self._prefill_task = asyncio.create_task(_run_prefill())

    @staticmethod
    def _visual_diff_ratio(prev_jpg: bytes | None, curr_jpg: bytes) -> float:
        """True changed-tile fraction (0.0..1.0) masking macOS menu bar & bottom Floating Bar."""
        if prev_jpg is None:
            return 1.0
        if prev_jpg == curr_jpg:
            return 0.0
        try:
            import numpy as np
            with Image.open(io.BytesIO(prev_jpg)) as im_a, Image.open(io.BytesIO(curr_jpg)) as im_b:
                a = np.asarray(im_a.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
                b = np.asarray(im_b.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
            diff = np.abs(a - b)
            diff[0, :] = 0  # mask menu-bar clock / network meter
            diff[int(36 * 0.76):, int(64 * 0.22):int(64 * 0.78)] = 0  # mask floating bar
            return float(np.count_nonzero(diff >= 15)) / float(35 * 64)
        except Exception:
            return 1.0

    # ------------------------------------------------------------ core loop
    async def _run_goal(
        self,
        goal: str,
        *,
        source: str,
        proactive_watch: bool = False,
        watch_frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
        early_partial: bool = False,
    ) -> dict[str, Any]:
        # Short utterances often reach final ASR without an intermediate partial.
        # Use the same clear grammar without needing a frame or model request.
        instant_clear = None if proactive_watch or early_partial else match_instant_clear(goal)
        if not instant_clear and not self._server_len_checked:
            self._server_len_checked = True
            if hasattr(self.llm, "detect_max_model_len"):
                srv_len = await self.llm.detect_max_model_len()  # type: ignore[attr-defined]
                eff = self.memory.set_server_max_model_len(srv_len)
                if srv_len is not None:
                    print(
                        f"[CONTEXT] Configured={self.cfg.context.max_tokens}, "
                        f"server_max_model_len={srv_len} -> effective_window={eff}",
                        flush=True,
                    )

        if not proactive_watch and not early_partial:
            self._tasks_processed += 1
            self._user_request_count += 1
            await self._emit("task.started", goal=goal, source=source)

        # Capture/prepare initial screenshot for this turn
        if instant_clear:
            initial_frame = None
        elif proactive_watch and watch_frame is not None:
            compact = self._downscale_frame(watch_frame, self.cfg.agent.watch_max_edge)
            self._frame_seq += 1
            compact = ScreenFrame(
                jpeg_bytes=compact.jpeg_bytes,
                width=compact.width,
                height=compact.height,
                seq=self._frame_seq,
                ts=compact.ts,
                mime_type=compact.mime_type,
            )
            initial_frame = self.history.save_frame(compact, label="watch")
            self._latest_frame = initial_frame
        elif early_partial:
            # Reuse the fresh cached frame (< 3.0s old) for zero synchronous capture latency and 100% KV-cache hit!
            # Only refresh when no frame exists yet or the cached frame is stale.
            fresh_needed = (
                self._latest_frame is None
                or (time.time() - self._latest_frame.ts) >= 3.0
            )
            initial_frame = self._latest_frame if not fresh_needed else await asyncio.to_thread(self._capture_if_enabled, "initial")
        elif (self.cfg.llm.uses_codex and self._fresh_frame_provider is not None
              and not self.cfg.agent.dry_run and not proactive_watch):
            # A cached stream frame can still show the previous window or task.
            initial_frame, _ = await self._capture_post_action_frame("initial", fresh_after=time.time())
        elif self._frame_provider is not None or self.cfg.agent.auto_capture_screen or self._latest_frame is None:
            # If the user just had a fresh frame recorded (< 2.0s ago, e.g. from partial speech or live stream)
            # and the screen has NOT visually changed, reuse it to hit 100% KV cache without re-uploading a 200KB JPEG.
            if (
                source == "voice"
                and self._latest_frame is not None
                and self._last_visual_seq_seen == self._latest_frame.seq
                and (time.time() - self._latest_frame.ts) < 2.0
                and self._frame_provider is not None
            ):
                cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                if cand is not None and self._visual_diff_ratio(self._latest_frame.jpeg_bytes, cand.jpeg_bytes) < 0.015:
                    initial_frame = self._latest_frame
                else:
                    initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
            else:
                initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
        else:
            initial_frame = self._latest_frame

        step = 0
        burst_steps = 0
        all_steps: list[dict[str, Any]] = []
        burst_action_results: list[ActionResult] = []
        any_gui_executed_in_task = False
        any_overlay_executed_in_task = False
        active_plan = ""
        recalled_history = ""
        pending_fast_frame: ScreenFrame | None = None
        pending_fast_summary = ""
        post_action_stale_note = ""
        recent_signatures: list[str] = []
        consecutive_waits = 0
        from_reflect = False
        post_think_frames: list[ScreenFrame] = []
        final_status = "max_steps"
        acted_any = (not proactive_watch) and (not early_partial)
        tracker = None
        if (self.cfg.llm.uses_codex and self.cfg.agent.codex_track_targets and not self.cfg.agent.dry_run
                and source in ("voice", "text") and not proactive_watch and not early_partial
                and self._fresh_frame_provider and self.cfg.agent.coord_space == "pixel"
                and self._resolved_target() == "macos"):
            if limit := repeat_limit(goal):
                tracker = TargetTracker(limit)
        next_click: ActionCommand | None = None
        local_count = 0
        browser_active = False
        browser_navigation = False
        form_factory = (getattr(self.executor, "form_guard", None)
                        if self.cfg.llm.uses_codex and not self.cfg.agent.dry_run
                        and source in ("voice", "text") and not proactive_watch and not early_partial else None)

        def _detect_cycle(sigs: list[str]) -> int:
            """Return cycle length (1, 2, or 3) if recent actions are repeating/oscillating, else 0."""
            for k in (1, 2, 3):
                if len(sigs) >= 2 * k and sigs[-k:] == sigs[-2 * k : -k]:
                    return k
            return 0

        try:
            while step < self.cfg.agent.max_steps_per_task:
                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break
                step += 1
                burst_steps += 1
                # A live screen-change note is expected when a target moves. A speech
                # interruption invalidates the goal, even if its new words are not final yet.
                if self._live_speech_event.is_set() or not self._resume_event.is_set():
                    tracker = None
                    next_click = None
                local_click, next_click = next_click, None

                # ============================================================
                # (a) FAST NO-COT ACTION PHASE (Closed Loop):
                #     Appends a user turn onto the shared append-only 128K memory
                #     -> 100% KV-cache prefix hit in the `chat` tree.
                #     Streams tokens & executes actions line-by-line immediately,
                #     then receives the updated screenshot directly until it
                #     stops outputting actions (`done`/`noop`/empty) or hits
                #     `fast_burst_max_steps`!
                # ============================================================
                attach_frame: ScreenFrame | None = None
                attach_extra_frames: list[ScreenFrame] = []
                had_live_motion = False
                pin_turn = False
                form = form_factory() if form_factory and not local_click else None
                output_rule = _MAC_OUTPUT if form else _FAST_OUTPUT
                if form and self.cfg.agent.codex_track_targets:
                    output_rule = _FOLLOW_OUTPUT + output_rule

                def _res_note(fr: ScreenFrame | None) -> str:
                    if fr is None:
                        return ""
                    if self.cfg.agent.coord_space == "pixel":
                        return f"Screenshot resolution: {fr.width}x{fr.height} pixels (X in 0..{fr.width}, Y in 0..{fr.height}).\n"
                    return "Coordinates: normalized 0..1000.\n"

                if step == 1 and instant_clear:
                    fast_user_text = f"[MODE: FAST_ACTION]\nUser request ({source}): {goal}"
                elif step == 1 and early_partial:
                    attach_frame = initial_frame
                    pin_turn = False
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: partial_speech (live streaming audio + screen — user is still speaking)\n"
                        f"Partial utterance so far: {goal}\n"
                        f"{_res_note(attach_frame)}"
                        "Evaluate the live partial speech together with the current screen and ongoing conversation. "
                        "If an immediate response is warranted right now, emit ONE safe action (`say \"...\"` for a timely reply, "
                        "or a reversible prep action like `open_app`, `open_url`, `scroll`, `click`). "
                        "Emit `noop` if still incomplete, nothing needs action yet, or the intent is destructive/irreversible."
                    )
                elif step == 1 and proactive_watch:
                    attach_frame = initial_frame
                    pin_turn = False
                    active_watch_block = (
                        "Active pending watches/tasks (keep monitoring these; do NOT repeat already-resolved alerts):\n"
                        + "\n".join(f"- {item}" for item in self._active_watch_items)
                        + "\n"
                        if self._active_watch_items
                        else ""
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: proactive_screen_change (changed_area={change_ratio * 100:.1f}%)\n"
                        f"{_res_note(attach_frame)}"
                        f"{active_watch_block}"
                        "The screen visually changed while you are observing live. Compare this new screenshot against the previous screenshot(s) in the conversation.\n"
                        "If the user asked you to monitor, watch, or report/narrate screen changes (or if an active interaction/condition calls for a response), immediately report what changed via `say \"...\"` (plus `done`) or take ONE action; output `noop` ONLY when no watch/narration is active and no proactive assistance is needed."
                    )
                elif step == 1 and not self._initial_frame_recorded:
                    attach_frame = initial_frame
                    pin_turn = True
                    self._initial_frame_recorded = True
                    frame_info = (
                        f"Initial screenshot seq={attach_frame.seq} captured at {attach_frame.ts_str} "
                        f"(archived in {self.history.history_path})."
                        if attach_frame is not None
                        else f"History archived in {self.history.history_path}."
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"User request ({source}): {goal}\n"
                        f"{frame_info}\n"
                        f"{_res_note(attach_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        + output_rule
                    )
                elif step == 1:
                    attach_frame = initial_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"New user request ({source}): {goal}\n"
                        f"{_res_note(attach_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        + output_rule
                    )
                elif not from_reflect:
                    # Fast closed-loop continuation: feed the freshly captured post-action screenshot
                    # AND any chronological motion frames + live audio updates that arrived AFTER it!
                    live_frames = self._drain_live_frames(
                        label=f"live_step_{step}",
                        min_ts=pending_fast_frame.ts if pending_fast_frame is not None else None,
                    )
                    if pending_fast_frame is not None:
                        live_frames = [fr for fr in live_frames if fr.seq != pending_fast_frame.seq]
                        live_frames.append(pending_fast_frame)
                        live_frames.sort(key=lambda fr: (fr.ts, fr.seq))
                    pending_fast_frame = None
                    motion_note = ""
                    if len(live_frames) >= 2:
                        had_live_motion = True
                        burst = pending_fast_summary.startswith("observe ")
                        if burst and form and self._visual_diff_ratio(
                            live_frames[0].jpeg_bytes, live_frames[-1].jpeg_bytes
                        ) > .01:
                            # An observed transition can separate two rounds with the same valid key.
                            recent_signatures.clear()
                        attach_frame, attach_extra_frames = self._sample_motion_frames(
                            live_frames, max_frames=10 if burst else 5
                        )
                        shown_frames = ([attach_frame] if attach_frame else []) + attach_extra_frames
                        seq_desc = " -> ".join(f"seq={f.seq}@{f.ts_str}" for f in shown_frames)
                        motion_note = (
                            f"Motion sequence attached ({len(shown_frames)} chronological frames: {seq_desc}; "
                            "the last attached image is the current live screen).\n"
                        )
                    elif len(live_frames) == 1:
                        attach_frame = live_frames[0]
                    else:
                        attach_frame = None
                    stream_notes = ""
                    if self._live_stream_notes:
                        stream_notes = "Live stream updates:\n- " + "\n- ".join(self._live_stream_notes) + "\n"
                        self._live_stream_notes.clear()
                    self._live_speech_event.clear()
                    plan_line = f"Active plan from planner: {active_plan}\n" if active_plan else ""
                    res_frame = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Goal: {goal}\n"
                        f"{_res_note(res_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task} (fast {burst_steps}/{self.cfg.agent.fast_burst_max_steps})\n"
                        f"Previous action: {pending_fast_summary}\n"
                        f"{motion_note}"
                        f"{post_action_stale_note}{stream_notes}"
                        f"{plan_line}"
                        "Inspect the latest screenshot and stream updates. If complete, emit `done \"brief summary\"`. "
                        + output_rule
                    )
                    pending_fast_summary = ""
                else:
                    # Previous reflect turn already appended the pre-think screenshot & JSON plan.
                    # If the screen kept changing in real time while planning, attach up to 3 chronological
                    # post-think frames ending with the freshest live frame!
                    from_reflect = False
                    for fresh in self._drain_live_frames(label=f"after_think_{step}"):
                        if not post_think_frames or fresh.seq != post_think_frames[-1].seq:
                            post_think_frames.append(fresh)
                    think_update_note = ""
                    if post_think_frames:
                        had_live_motion = len(post_think_frames) >= 2
                        attach_frame, attach_extra_frames = self._sample_motion_frames(post_think_frames, max_frames=5)
                        seq_span = (
                            f"seq={post_think_frames[0].seq}..{post_think_frames[-1].seq}"
                            if len(post_think_frames) > 1
                            else f"seq={post_think_frames[-1].seq}"
                        )
                        think_update_note = (
                            f"Live screen updated while planning ({len(post_think_frames)} frame(s) archived: {seq_span}). "
                            "Verify the latest live screenshot below before acting (re-ground coordinates or adapt if the scene moved).\n"
                        )
                        post_think_frames = []
                    stream_notes = ""
                    if self._live_stream_notes:
                        stream_notes = "Live stream updates during planning:\n- " + "\n- ".join(self._live_stream_notes) + "\n"
                        self._live_stream_notes.clear()
                    self._live_speech_event.clear()
                    recall_block = (
                        f"\nRecalled excerpts from {self.history.history_path}:\n{recalled_history}\n"
                        if recalled_history
                        else "\n"
                    )
                    res_frame = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Goal: {goal}\n"
                        f"{_res_note(res_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        f"{think_update_note}"
                        f"{post_action_stale_note}{stream_notes}"
                        f"Execute the planner's next_action_plan: {active_plan}"
                        f"{recall_block}\n"
                        + output_rule
                    )
                    recalled_history = ""

                # Use unmarked pixels, not the red pointer added to model images.
                before_click = self._latest_frame
                if had_live_motion or before_click is None or time.time() - before_click.ts > 0.4:
                    local_click = None
                if local_click is None and local_count:
                    fast_user_text += f"\nThe local tracker made {local_count} additional clicks. Check current progress."
                    local_count = 0
                latest_attached = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                if latest_attached is not None and local_click is None:
                    self._last_visual_seq_seen = latest_attached.seq
                post_action_stale_note = ""
                ephemeral_probe = step == 1 and (proactive_watch or early_partial)

                def _commit_ephemeral_user() -> None:
                    if self.memory.append_user(
                        fast_user_text, frame=attach_frame, extra_frames=attach_extra_frames or None, tag=f"fast_prompt_step_{step}"
                    ):
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                if local_click:
                    # Keep local steps in the action log without replaying images as model turns.
                    action_messages = []
                elif ephemeral_probe:
                    action_messages = self.memory.messages_with_ephemeral_user(
                        fast_user_text, frame=attach_frame, extra_frames=attach_extra_frames or None
                    )
                else:
                    evicted_fast = self.memory.append_user(
                        fast_user_text,
                        frame=attach_frame,
                        extra_frames=attach_extra_frames or None,
                        tag="initial_fast_action" if pin_turn else f"fast_prompt_step_{step}",
                        pinned=pin_turn,
                    )
                    if evicted_fast:
                        # Compaction already invalidated the Codex thread prefix. Limit
                        # image replay here, never mutate the prefix on ordinary turns.
                        if self.cfg.llm.uses_codex and not self.cfg.context.keep_initial_frame:
                            self.memory.prune_old_images(keep_recent_frames=3)
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                    action_messages = self.memory.messages()

                parser = LineActionParser()
                raw_chunks: list[str] = []
                step_results: list[ActionResult] = []
                cmd_queue: asyncio.Queue[ActionCommand | None] = asyncio.Queue()

                async def executor_worker() -> None:
                    while True:
                        cmd = await cmd_queue.get()
                        if cmd is None:
                            return
                        first_verb = step_results[0].command.verb if step_results else cmd.verb
                        if step_results and (first_verb in {"hold", "follow"} or cmd.verb in {"hold", "follow"}):
                            return
                        if form and step_results and (first_verb.startswith("browser_") or first_verb in {"ellipse", "circle"}):
                            return
                        form_step = form and first_verb == "click"
                        if form and step_results and first_verb in {"click", "type", "press", "hotkey"} and (
                            not form_step or not step_results[-1].ok or len(step_results) >= 8
                            or cmd.verb not in {"click", "type"}
                            or self._live_speech_event.is_set() or not self._resume_event.is_set()
                        ):
                            return
                        if local_click and (not self._resume_event.is_set() or self._live_speech_event.is_set()):
                            continue
                        if not self._resume_event.is_set():
                            try:
                                await asyncio.wait_for(self._resume_event.wait(), timeout=6.0)
                            except TimeoutError:
                                self._resume_event.set()
                        if self._cancel_event.is_set():
                            continue
                        if early_partial and cmd.verb.lower() not in _EARLY_PARTIAL_SAFE_VERBS:
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                error="deferred_until_final_speech",
                                elapsed_ms=0.0,
                                simulated=True,
                            )
                            step_results.append(res)
                            continue
                        if form and browser_active and before_click and cmd.verb == "ellipse":
                            cmd = pad_text_ellipse(before_click, cmd)
                        await self._emit("action.emit", step=step, raw=cmd.raw, verb=cmd.verb, args=cmd.args)
                        if cmd.verb == "wait":
                            # Event-driven interruptible wait:
                            # - Wakes immediately (<1ms) when live speech arrives.
                            # - For visual animations, collects a compact multi-frame motion burst rather than aborting on 1 frame.
                            t_w0 = time.perf_counter()
                            wait_ms = max(50, min(int(cmd.args.get("ms", 500)), 2500))
                            # Replace repeated model polls only after it identifies a loading page.
                            if form and cmd.args.get("motion") and self._fresh_frame_provider:
                                await self._observe_motion(min(3000, int(cmd.args["ms"])))
                            elif browser_navigation and self._frame_provider and before_click and await wait_for_browser_content(
                                before_click,
                                lambda: self._frame_provider(self._frame_seq + 1),
                                lambda: self._cancel_event.is_set() or self._live_speech_event.is_set(),
                            ):
                                # The motion queue may lag behind the latest browser frame.
                                # Use the normal single-frame capture below.
                                self._live_stream_frames.clear()
                            elif form and self._fresh_frame_provider and before_click and not browser_navigation:
                                await self._observe_motion(wait_ms, until_changed=before_click)
                            elif not self._live_speech_event.is_set() and not self._cancel_event.is_set():
                                if not self._live_stream_frames and not self._live_stream_notes:
                                    self._live_stream_event.clear()
                                    try:
                                        await asyncio.wait_for(self._live_stream_event.wait(), timeout=wait_ms / 1000.0)
                                    except TimeoutError:
                                        pass
                                    # If woken by visual motion (not speech), allow up to 180ms coalesce to capture trajectory frames
                                    rem_s = (wait_ms / 1000.0) - (time.perf_counter() - t_w0)
                                    if not self._live_speech_event.is_set() and self._live_stream_frames and rem_s > 0.04:
                                        try:
                                            await asyncio.wait_for(self._live_speech_event.wait(), timeout=min(0.18, rem_s))
                                        except TimeoutError:
                                            pass
                                elif self._live_stream_frames:
                                    # Ongoing continuous animation: observe up to min(wait_ms, 550ms), waking instantly on speech
                                    try:
                                        await asyncio.wait_for(self._live_speech_event.wait(), timeout=min(wait_ms, 550) / 1000.0)
                                    except TimeoutError:
                                        pass
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                elapsed_ms=(time.perf_counter() - t_w0) * 1000.0,
                            )
                        elif cmd.verb in {"hold", "follow"}:
                            if form and latest_attached and not self._live_speech_event.is_set():
                                res = await self.executor.execute(cmd, latest_attached)
                            else:
                                res = ActionResult(cmd, ok=False, error="Requires an active macOS Codex screen.")
                        elif form_step:
                            res = await self.executor.execute_form_step(cmd, self._latest_frame, form, not step_results)
                        else:
                            res = await self.executor.execute(cmd, self._latest_frame)
                        step_results.append(res)
                        await self._emit("action.result", step=step, **res.to_dict())
                        if cmd.verb == "say" and str(cmd.args.get("text", "")).strip():
                            await self._emit("assistant.reply", step=step, source="fast", text=str(cmd.args["text"]).strip())

                worker = asyncio.create_task(executor_worker())
                try:
                    if local_click:
                        raw_chunks.append(local_click.raw + " # local target tracking")
                        cmd_queue.put_nowait(local_click)
                    elif step == 1 and instant_clear:
                        raw_chunks.append(instant_clear.raw)
                        cmd_queue.put_nowait(instant_clear)
                    else:
                        async for delta in self.llm.stream_fast_action(action_messages):
                            if self._cancel_event.is_set():
                                break
                            raw_chunks.append(delta)
                            for cmd in parser.feed(delta):
                                cmd_queue.put_nowait(cmd)
                        if not self._cancel_event.is_set():
                            for cmd in parser.flush():
                                cmd_queue.put_nowait(cmd)
                    cmd_queue.put_nowait(None)
                    await worker
                except BaseException:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    # Lossless interrupt commit: record already-executed lines so KV cache & action state stay intact!
                    executed_lines = [r.command.raw for r in step_results if r.command.verb != "noop"]
                    partial_reply = (
                        "\n".join(executed_lines) + "\n# interrupted by user"
                        if executed_lines
                        else "# interrupted by user before any action executed"
                    )
                    self.history.log_actions(step, partial_reply, step_results, ttft_ms=self.llm.last_ttft_ms)
                    if not local_click and (not ephemeral_probe or executed_lines):
                        if ephemeral_probe:
                            _commit_ephemeral_user()
                        self.memory.append_assistant(partial_reply, tag=f"fast_interrupted_step_{step}")
                    raise

                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break

                local_step = bool(local_click or (instant_clear and step == 1))
                fast_usage = {} if local_step else dict(self.llm.last_usage)
                ttft_ms = 0.0 if local_step else self.llm.last_ttft_ms
                self.memory.record_usage(fast_usage)
                raw_action_text = "".join(raw_chunks).strip() or "noop"
                self.history.log_actions(step, raw_action_text, step_results, ttft_ms=ttft_ms)

                # Early partial-speech speculative step: execute at most 1 safe prep action,
                # capture the updated post-action frame, and return immediately without slow reflection.
                if early_partial:
                    executed_safe = [
                        r for r in step_results
                        if r.command.verb.lower() in _EARLY_PARTIAL_SAFE_VERBS
                        and r.command.verb.lower() != "noop"
                        and not r.error
                    ]
                    if executed_safe:
                        _commit_ephemeral_user()
                        self.memory.append_assistant(raw_action_text, tag=f"fast_reply_step_{step}")
                        acted_any = True
                        if any(r.command.verb not in _OVERLAY_VERBS for r in executed_safe):
                            if self.cfg.agent.post_action_settle_ms > 0 and not self.cfg.agent.dry_run:
                                await asyncio.sleep(self.cfg.agent.post_action_settle_ms / 1000.0)
                            if all(r.command.verb == "wait" for r in executed_safe):
                                self._capture_if_enabled("after_early_action")
                            else:
                                await self._capture_post_action_frame(
                                    "after_early_action",
                                    fresh_after=time.time(),
                                )
                        final_status = "early_acted"
                    else:
                        final_status = "early_noop"
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                # Proactive screen watch returning `noop` keeps rolling memory 100% unpolluted (Design 3):
                # frame is still archived on disk in HistoryStore, while KV-cache prefix stays untouched!
                has_real_action = any(r.command.verb != "noop" for r in step_results)
                if proactive_watch and step == 1 and not has_real_action:
                    final_status = "noop"
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                if ephemeral_probe:
                    _commit_ephemeral_user()
                if local_click and step_results:
                    local_count += 1
                elif not local_click:
                    self.memory.append_assistant(raw_action_text, tag=f"fast_reply_step_{step}")

                if proactive_watch and step == 1 and has_real_action:
                    acted_any = True
                    self._state = "running"
                    self._tasks_processed += 1
                    first_summary = next((r.command.raw for r in step_results if r.command.verb != "noop"), "Proactive assist")
                    await self._emit("task.started", goal=f"[Proactive] {first_summary[:80]}", source="screen_watch")

                had_gui_action = any(
                    r.command.verb not in ("say", "done", "noop", "escalate", *_OVERLAY_VERBS) for r in step_results
                )
                had_overlay = any(r.command.verb in _OVERLAY_VERBS for r in step_results)
                any_overlay_executed_in_task |= had_overlay
                is_pure_wait = bool(step_results) and all(r.command.verb == "wait" for r in step_results)
                fast_escalated = any(r.command.verb == "escalate" for r in step_results)
                if had_gui_action:
                    any_gui_executed_in_task = True
                click = (step_results[0].command if len(step_results) == 1 and step_results[0].ok
                         and not step_results[0].simulated and step_results[0].command.verb == "click"
                         and step_results[0].command.args.get("button", "left") == "left" else None)
                settle = self.cfg.agent.post_action_settle_ms / 1000.0
                post_frame: ScreenFrame | None = None
                post_frame_fresh = True
                if form and step_results:
                    action = step_results[-1].command
                    if action.verb == "open_app":
                        browser_active = action.args["text"].lower() in {"edge", "microsoft edge", "chrome", "google chrome"}
                    elif action.verb.startswith("browser_"):
                        browser_active = True
                browser_navigation = bool(form and browser_active and step_results and step_results[-1].ok
                                          and (click or action.verb in {"browser_url", "browser_search", "press"}))
                if had_gui_action and not is_pure_wait and settle > 0 and not self.cfg.agent.dry_run:
                    if not browser_active and form and tracker is None and step_results[-1].command.verb in {
                        "click", "type", "press", "hotkey", "hold", "drag", "follow",
                    }:
                        # A button's mouse-up can precede navigation by several display frames.
                        # Let the actual transition wake us instead of pulling the same button again.
                        if click and form.button:
                            settle += self.cfg.agent.post_action_fresh_timeout_ms / 1000.0
                        post_frame = await self._stream_feedback(f"after_step_{step}", step_results[-1].finished_at, settle)
                    else:
                        await asyncio.sleep(min(settle, 0.09) if local_click else settle)
                if had_gui_action and not (is_pure_wait and self._live_stream_frames):
                    if is_pure_wait:
                        post_frame = self._capture_if_enabled(f"after_step_{step}")
                    elif post_frame is None:
                        post_frame, post_frame_fresh = await self._capture_post_action_frame(
                            f"after_step_{step}",
                            fresh_after=time.time(),
                        )
                if tracker and tracker.remaining > 0:
                    if is_pure_wait:
                        tracker.expected = None
                    elif click and before_click and post_frame and post_frame_fresh:
                        next_click = tracker.follow(before_click, post_frame, click)
                    else:
                        tracker = None
                if had_gui_action and not is_pure_wait and not post_frame_fresh:
                    post_action_stale_note = (
                        "IMPORTANT: the post-action screenshot above could NOT be confirmed as fresh "
                        "(screen stream lagged behind your last action). Do NOT blindly repeat a toggle action "
                        "such as pressing space or clicking play/pause; emit `wait 600` and re-check first.\n"
                    )
                verify_ink = bool(form and len(step_results) == 1 and step_results[0].ok
                                  and step_results[0].command.verb in {"circle", "ellipse"})
                ink_closed = None
                if verify_ink and before_click and post_frame and post_frame_fresh:
                    ink_closed = closed_ink(before_click, post_frame, step_results[0].command)
                    print(f"[INK] Enclosed region detected: {ink_closed}", flush=True)
                    if ink_closed is False:
                        post_action_stale_note += "New ink did not enclose the requested area. Do not claim completion.\n"
                    elif ink_closed is True:
                        post_action_stale_note += "Ink encloses an area. Verify placement and content against the user's request.\n"
                marker_pt: tuple[int, int] | None = None
                if post_frame is not None and had_gui_action and not is_pure_wait:
                    post_frame, marker_pt = self._annotate_pointer_marker(
                        post_frame,
                        step_results,
                        coord_space=self.cfg.agent.coord_space,
                    )
                burst_action_results.extend(step_results)

                step_signature = "|".join(r.command.raw.strip().lower() for r in step_results)
                if is_pure_wait:
                    # Consecutive `wait` steps are normal when observing live motion; allow extended fast observation
                    # while frames are actively changing so slow reflection never interrupts mid-animation.
                    consecutive_waits += 1
                    if browser_active or form:
                        burst_steps = max(0, burst_steps - 1)
                    cycle_len = 0
                    active_motion_now = had_live_motion or bool(self._live_stream_frames) or (attach_frame is not None and step > 1)
                    wait_cap = 16 if (had_live_motion or bool(self._live_stream_frames)) else 8
                    repeated_same_action = consecutive_waits >= wait_cap
                    if active_motion_now and burst_steps >= self.cfg.agent.fast_burst_max_steps - 1 and consecutive_waits < wait_cap:
                        burst_steps = max(1, self.cfg.agent.fast_burst_max_steps - 2)
                else:
                    consecutive_waits = 0
                    if had_gui_action and step_signature:
                        recent_signatures.append(step_signature)
                        if len(recent_signatures) > 8:
                            recent_signatures = recent_signatures[-8:]
                    cycle_len = _detect_cycle(recent_signatures) if had_gui_action else 0
                    # Verify progress on two identical clicks. The third still forces review.
                    if (click and cycle_len == 1 and before_click and post_frame and post_frame_fresh
                            and recent_signatures[-3:-2] != [step_signature]):
                        if browser_active and self._visual_diff_ratio(before_click.jpeg_bytes, post_frame.jpeg_bytes) > 0.03:
                            cycle_len = 0
                        elif form and not form.button and changed_at_click(before_click, post_frame, click):
                            cycle_len = 0
                    repeated_same_action = cycle_len > 0

                fast_emitted_done = any(r.command.verb == "done" for r in step_results)
                fast_stopped = (
                    (not step_results)
                    or verify_ink
                    or fast_emitted_done
                    or fast_escalated
                    or (not had_gui_action)
                    or repeated_same_action
                    or (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps))
                    or (step >= self.cfg.agent.max_steps_per_task)
                )

                if not fast_stopped:
                    # Keep running in the ultra-fast no-CoT closed loop until Fast finishes, loops, or hits burst cap!
                    pending_fast_frame = post_frame
                    summary = "; ".join(
                        f"{r.command.raw} -> {'OK' if r.ok else f'ERR({r.error})'}" for r in step_results
                    )
                    if marker_pt is not None:
                        summary += f" (red crosshair marks exact landing point {marker_pt[0]}, {marker_pt[1]})"
                    pending_fast_summary = summary
                    from_reflect = False
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    continue

                next_click = None
                local_count = 0  # The verifier receives the complete burst of action results.
                if tracker:
                    tracker.expected = None

                # Smart reflection policy:
                #   - A successful overlay-only turn is complete even in always-reflect mode.
                #   - For ANY task that executed GUI actions (or had errors/loops/empty stop), ALWAYS call
                #     the Slow Planner/Verifier once the fast loop stops so complex tasks never end prematurely!
                had_error = any(not r.ok for r in burst_action_results)
                hit_burst_cap = (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps)) and not fast_emitted_done
                empty_stop = not step_results
                fast_gave_up_noop = (not has_real_action) and (not proactive_watch)
                needs_reflect = (
                    self.cfg.agent.reflect_mode.lower() == "always"
                    or any_gui_executed_in_task
                    or fast_escalated
                    or fast_gave_up_noop
                    or had_error
                    or repeated_same_action
                    or hit_burst_cap
                    or empty_stop
                )

                # ScreenCaptureKit excludes our HUD, so the reflector cannot verify it visually.
                if (
                    any_overlay_executed_in_task
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                    and (fast_emitted_done or (not had_gui_action and had_overlay))
                ):
                    needs_reflect = False

                # Proactive screen-watch pure commentary/alert (`say` without GUI clicks/errors/escalate):
                # `say "..."` already streamed immediately to the user (0ms added alert latency).
                # Design 2: when the user has prior active requests in this session, run low-think System 2
                # state cleanup right after speaking to remove ONLY the fulfilled alert while preserving
                # every unfinished outer/nested watch task verbatim!
                if (
                    proactive_watch
                    and has_real_action
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                ):
                    spoken_lines = [
                        str(r.command.args.get("text", "")).strip()
                        for r in step_results
                        if r.command.verb == "say" and str(r.command.args.get("text", "")).strip()
                    ]
                    if spoken_lines and self._user_request_count > 0 and not self._cancel_event.is_set():
                        cleanup = await self.reflector.cleanup_proactive_state(
                            spoken_summary="\n".join(spoken_lines),
                            current_watches=list(self._active_watch_items),
                            memory=self.memory,
                            step=step,
                        )
                        self._active_watch_items = (
                            list(cleanup.remaining_active_watches) if cleanup.should_keep_watching else []
                        )
                        await self._emit(
                            "reflection.state_cleanup",
                            step=step,
                            resolved_items=cleanup.resolved_items,
                            remaining_active_watches=list(self._active_watch_items),
                            should_keep_watching=cleanup.should_keep_watching,
                            elapsed_ms=round(cleanup.elapsed_ms, 1),
                        )
                    needs_reflect = False

                if not needs_reflect:
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    final_status = "completed"
                    break

                # ============================================================
                # (b) POST-BURST LOW-THINK PLANNER & VERIFIER PHASE:
                #     Verifies completion quality and produces an ordered
                #     milestone plan that persists across the next fast burst!
                #     Records changed live frames in background while thinking
                #     so real-time dynamic apps/games have ZERO visual blind spots.
                # ============================================================
                if cycle_len > 0:
                    loop_note = (
                        f"Fast executor entered a {cycle_len}-step repeating loop ({' -> '.join(recent_signatures[-cycle_len:])}). "
                        "Abandon this failing sequence and choose a completely different strategy toward the main goal."
                    )
                elif consecutive_waits >= 6:
                    loop_note = (
                        f"Fast executor waited {consecutive_waits} consecutive steps without acting. "
                        "Check the latest screen state and decide whether to act now or conclude."
                    )
                elif fast_gave_up_noop:
                    loop_note = (
                        "Fast executor emitted `noop` without answering or acting on the user's direct request. "
                        "Do not leave a user request unanswered: set task_completed=false, should_continue=true, and instruct the fast executor to reply via `say \"...\"` + `done` or perform the requested action."
                    )
                else:
                    loop_note = ""

                if post_frame is None and self._live_stream_frames:
                    drained_pre_reflect = self._drain_live_frames(label=f"pre_reflect_{step}")
                    if drained_pre_reflect:
                        post_frame = drained_pre_reflect[-1]

                think_captured_frames: list[ScreenFrame] = []
                think_stop = asyncio.Event()

                async def _record_frames_during_think() -> None:
                    interval_s = max(0.18, self.cfg.agent.think_frame_interval_ms / 1000.0)
                    last_raw_bytes: bytes | None = self._latest_frame.jpeg_bytes if self._latest_frame is not None else None
                    while not think_stop.is_set() and not self._cancel_event.is_set():
                        if not self._live_stream_frames:
                            self._live_stream_event.clear()
                            try:
                                await asyncio.wait_for(self._live_stream_event.wait(), timeout=interval_s)
                            except TimeoutError:
                                pass
                        if think_stop.is_set() or self._cancel_event.is_set():
                            break
                        candidates: list[ScreenFrame] = []
                        if self._live_stream_frames:
                            candidates.extend(self._live_stream_frames)
                            self._live_stream_frames.clear()
                        elif self._frame_provider is not None:
                            try:
                                cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                                if cand is not None:
                                    candidates.append(cand)
                            except Exception:
                                pass
                        for cand in candidates:
                            if cand.jpeg_bytes == last_raw_bytes:
                                continue
                            ratio = await asyncio.to_thread(self._visual_diff_ratio, last_raw_bytes, cand.jpeg_bytes)
                            if ratio < 0.015:
                                continue
                            last_raw_bytes = cand.jpeg_bytes
                            prev_seq = self._frame_seq
                            saved = self._ingest_live_frame(cand, label="during_think")
                            if saved.seq != prev_seq:
                                think_captured_frames.append(saved)

                think_recorder = asyncio.create_task(_record_frames_during_think())
                try:
                    await self._emit("reflection.started", step=step)
                    report = await self.reflector.evaluate(
                        goal=goal,
                        step=step,
                        action_results=burst_action_results,
                        memory=self.memory,
                        post_action_frame=post_frame,
                        history_path=str(self.history.history_path),
                        loop_note=loop_note,
                        frame_warning=post_action_stale_note,
                        history_bounds=self.history.time_bounds(),
                        session_index=self.history.session_index(),
                    )
                    burst_action_results = []
                    burst_steps = 0
                    recent_signatures.clear()
                    consecutive_waits = 0
                    from_reflect = True
                    if report.evicted_before_call:
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                    decision = report.decision
                    if ink_closed is False and decision.task_completed:
                        decision = ReflectionDecision(task_completed=False, should_continue=False)
                    self._last_reflection = decision
                    self.history.log_reflection(
                        step,
                        decision,
                        elapsed_ms=report.elapsed_ms,
                        reasoning_preview=report.reasoning_content,
                    )

                    # Slow-model tool loop: supports BOTH interval history recall (actions + screenshots)
                    # AND controlled local bash execution (`run_bash ...`), strictly Append-Only for 100% KV hit.
                    tool_rounds = 0
                    max_tool_rounds = max(1, int(self.cfg.agent.slow_max_tool_rounds))
                    while decision.should_continue and tool_rounds < max_tool_rounds:
                        recall_req = parse_recall_directive(decision.next_action_plan)
                        bash_cmd = (
                            parse_bash_directive(decision.next_action_plan)
                            if (recall_req is None and self.cfg.agent.allow_slow_bash and not self.cfg.llm.uses_codex)
                            else None
                        )
                        if recall_req is None and bash_cmd is None:
                            break
                        tool_rounds += 1
                        if recall_req is not None:
                            await self._emit("history.recalling", step=step, request=decision.next_action_plan[:80])
                            recalled = self.history.recall_window(
                                recall_req["start"],
                                recall_req["end"],
                                last_seconds=recall_req["last_seconds"],
                                keyword=recall_req["keyword"],
                                range_kind=recall_req.get("range_kind"),
                                range_start=recall_req.get("range_start"),
                                range_end=recall_req.get("range_end"),
                            )
                            self.history.log_recall(recalled)
                            await self._emit(
                                "history.recalled",
                                step=step,
                                range=recalled.range_desc or f"{recalled.start_ts_str}..{recalled.end_ts_str}",
                                keyword=recalled.keyword,
                                matched_lines=recalled.total_matched_lines,
                                attached_frames=len(recalled.frames),
                            )
                            report = await self.reflector.evaluate_with_recall(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                recalled=recalled,
                                history_path=str(self.history.history_path),
                                recall_index=tool_rounds,
                            )
                        else:
                            assert bash_cmd is not None
                            await self._emit("bash.started", step=step, command=bash_cmd)
                            bash_res = await run_safe_bash(
                                bash_cmd,
                                cwd=self.history.session_dir,
                                timeout_s=self.cfg.agent.slow_bash_timeout_s,
                            )
                            self.history.log_bash(
                                bash_res.command,
                                exit_code=bash_res.exit_code,
                                elapsed_ms=bash_res.elapsed_ms,
                                stdout=bash_res.stdout,
                                stderr=bash_res.stderr,
                                blocked=bash_res.blocked,
                            )
                            await self._emit(
                                "bash.result",
                                step=step,
                                command=bash_res.command,
                                exit_code=bash_res.exit_code,
                                blocked=bash_res.blocked,
                                timed_out=bash_res.timed_out,
                                elapsed_ms=round(bash_res.elapsed_ms, 1),
                            )
                            report = await self.reflector.evaluate_with_bash(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                bash_result=bash_res,
                                tool_index=tool_rounds,
                            )
                        if report.evicted_before_call:
                            st = self.memory.stats()
                            self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                        decision = report.decision
                        self._last_reflection = decision
                        self.history.log_reflection(
                            step,
                            decision,
                            elapsed_ms=report.elapsed_ms,
                            reasoning_preview=report.reasoning_content,
                        )
                finally:
                    think_stop.set()
                    think_recorder.cancel()
                    await asyncio.gather(think_recorder, return_exceptions=True)

                # Grab any final post-think frames if the screen actually changed meaningfully while thinking
                if self._live_stream_frames:
                    for saved_end in self._drain_live_frames(label="during_think"):
                        if not think_captured_frames or saved_end.seq != think_captured_frames[-1].seq:
                            think_captured_frames.append(saved_end)
                elif self._frame_provider is not None and not decision.task_completed and decision.should_continue:
                    try:
                        end_cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                    except Exception:
                        end_cand = None
                    if end_cand is not None:
                        prev_b = (think_captured_frames[-1] if think_captured_frames else self._latest_frame)
                        ratio = await asyncio.to_thread(
                            self._visual_diff_ratio,
                            prev_b.jpeg_bytes if prev_b is not None else None,
                            end_cand.jpeg_bytes,
                        )
                        if ratio >= 0.015:
                            prev_seq = self._frame_seq
                            saved_end = self._ingest_live_frame(end_cand, label="during_think")
                            if saved_end.seq != prev_seq:
                                think_captured_frames.append(saved_end)
                post_think_frames = think_captured_frames

                ctx_stats = self.memory.stats()
                await self._emit(
                    "reflection.json",
                    step=step,
                    decision=decision.model_dump(),
                    elapsed_ms=round(report.elapsed_ms, 1),
                    usage=report.usage,
                    has_reasoning=bool(report.reasoning_content),
                )
                await self._emit("context.stats", **ctx_stats)

                all_steps.append({
                    "step": step,
                    "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                    "fast_usage": fast_usage,
                    "actions": [r.to_dict() for r in step_results],
                    "reflection": decision.model_dump(),
                    "reflection_elapsed_ms": round(report.elapsed_ms, 1),
                    "reflection_usage": report.usage,
                })

                if decision.task_completed:
                    # If the slow model returned `task_completed=true` WITH a user-facing `say "..."` in
                    # `next_action_plan` (e.g. right after `run_bash` or `recall_history`), deliver that
                    # bubble directly to the user so the answer is never silently dropped!
                    plan_txt = (decision.next_action_plan or "").strip()
                    if plan_txt:
                        say_cmd = parse_action_line(plan_txt.splitlines()[0])
                        if say_cmd is not None and say_cmd.verb == "say" and say_cmd.args.get("text"):
                            say_text = str(say_cmd.args["text"])
                            await self._emit("assistant.reply", step=step, text=say_text)
                            await self._emit("action.emit", step=step, raw=say_cmd.raw, verb=say_cmd.verb, args=say_cmd.args)
                            say_res = await self.executor.execute(say_cmd, post_frame or initial_frame)
                            await self._emit("action.result", step=step, **say_res.to_dict())
                            self.history.log_actions(step, say_cmd.raw, [say_res])
                    final_status = "completed"
                    break
                if not decision.should_continue:
                    final_status = "paused"
                    break
                active_plan = decision.next_action_plan

            # Once model output stops, proactively rollover if >= idle watermark & warm-prefill KV cache!
            if final_status != "stopped":
                llm_url = getattr(getattr(self.llm, "cfg", None), "base_url", "") or ""
                is_public_wan = bool(llm_url) and not llm_url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
                if (
                    is_public_wan
                    and not getattr(self.llm, "_dedup_enabled", False)
                    and not early_partial
                    and not proactive_watch
                    and self.memory.stats()["attached_images"] > 6
                ):
                    self.memory.prune_old_images(keep_recent_frames=3)
                if self.memory.should_idle_rollover():
                    if self.memory.rollover_for_prefill():
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                self._schedule_background_prefill()

            result = {
                "status": final_status,
                "goal": goal,
                "total_steps": step,
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
                "context": self.memory.stats(),
            }
            if acted_any:
                await self._emit("task.completed", status=final_status, goal=goal, total_steps=step)
            return result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit("error", message=str(exc), goal=goal, step=step)
            if acted_any:
                await self._emit("task.completed", status="error", goal=goal, total_steps=step)
            return {
                "status": "error",
                "goal": goal,
                "total_steps": step,
                "error": str(exc),
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "context": self.memory.stats(),
            }
        finally:
            if acted_any:
                self.last_action_finished_at = time.monotonic()
            self._state = "idle"
            self._current_goal = None
            queued = self._pending_partial_text
            if early_partial and queued and not self._cancel_event.is_set():
                self._pending_partial_text = None
                self._partial_requeue_task = asyncio.create_task(self.submit_partial_speech(queued, wait=False))

    async def aclose(self) -> None:
        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        await self.stop_current(reason="shutdown")
        if self._owns_llm:
            if hasattr(self.llm, "aclose"):
                await self.llm.aclose()
        elif hasattr(self.llm, "release_remote_session"):
            await self.llm.release_remote_session()  # type: ignore[attr-defined]
        if self._owns_asr and hasattr(self.asr, "aclose"):
            await self.asr.aclose()  # type: ignore[attr-defined]
