from io import BytesIO

from PIL import Image, ImageDraw

from skydive_agent.agent.follow import HorizontalTarget
from skydive_agent.types import ScreenFrame


def _frame(*centers, fill="skyblue", cover=False, y=94):
    image = Image.new("RGB", (400, 220), "#142439")
    draw = ImageDraw.Draw(image)
    for x in centers:
        draw.rounded_rectangle((x - 50, y - 19, x + 50, y + 19), 4, fill=fill)
        draw.text((x, y), "Tracking", anchor="mm", fill="black")
        if cover:
            draw.rectangle((x - 45, y - 10, x + 45, y + 10), fill="#303344")
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=55)
    return ScreenFrame(buf.getvalue(), *image.size)


def test_follow_relocates_text_card_with_obscured_center():
    target = HorizontalTarget.acquire(_frame(110), 105, 96)
    assert target is not None
    x, y = target.locate(_frame(280, cover=True))
    assert abs(x - 280) <= 1 and y == 96


def test_follow_abstains_on_loss_or_ambiguity():
    assert HorizontalTarget.acquire(_frame(), 100, 94) is None
    assert HorizontalTarget.acquire(_frame(100, 280), 100, 94) is None
    target = HorizontalTarget.acquire(_frame(100), 100, 94)
    assert target is not None
    for frame in (_frame(), _frame(80, 200), _frame(200, y=150), _frame(200, fill="orange")):
        assert target.locate(frame) is None


def test_follow_uses_fresh_position_and_releases_on_loss(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.api.skydive_session import _SkydiveWireExecutor
    from skydive_agent.types import ActionResult

    frames = iter([_frame(150), _frame(200, cover=True), _frame()])
    moves = []

    async def fresh(seq):
        return next(frames)

    async def execute(cmd, frame):
        moves.append((cmd.verb, cmd.args['x']))
        return ActionResult(cmd)

    rt = SimpleNamespace(cfg=SimpleNamespace(agent=SimpleNamespace(coord_space='pixel', codex_track_targets=True)),
                         _cancel_event=asyncio.Event(), _live_speech_event=asyncio.Event(),
                         _resume_event=asyncio.Event())
    rt._resume_event.set()
    session = SimpleNamespace(base_runtime=rt, runtime=rt, mode='drive', display_id=1,
                              latest_app_seq=0, _capture_fresh_frame=fresh)
    wire = _SkydiveWireExecutor(session)
    monkeypatch.setattr(wire, "_mac_codex_drive", lambda: True)
    monkeypatch.setattr(wire._local_macos, "execute", execute)
    cmd = parse_action_line("follow 100 96 2000")
    assert parse_action_line("follow 100 96 5001") is None
    result = asyncio.run(wire.execute(cmd, _frame(100)))
    assert not result.ok and 'lost' in result.error
    assert moves == [('mouse_down',150), ('drag_move',200), ('mouse_up',200)]
