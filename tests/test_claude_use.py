"""Claude use on Jog: today's Claude use in one short line (Casey, 9 Dec, yes to 1371).

Also the two fixes the line needs to have anything true to say in real use: the
chat runs save the Claude limits, and the limits are read where the CLI puts them.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_code_core.frontend import NoticeLevel
from claude_code_core.parser import parse_line
from claude_code_core.types import MessageType, RateLimitInfo, StreamEvent
from claude_discord import claude_use
from claude_discord.database.models import init_db
from claude_discord.database.repository import UsageStatsRepository
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.jog import JogFacts, JogSettings, build_jog_notice, fit_body, gather_jog_facts

#: A fixed afternoon (local time) so the day key never depends on when tests run.
NOW = datetime(2026, 12, 9, 15, 0).astimezone()
LATER = int(NOW.timestamp()) + 3 * 86400


async def _usage_db(tmp_path: Path, readings: dict[str, float], *, resets_at: int = LATER) -> str:
    db = str(tmp_path / "sessions.db")
    await init_db(db)
    repo = UsageStatsRepository(db)
    for name, utilization in readings.items():
        await repo.upsert(RateLimitInfo(name, "allowed", utilization, resets_at))
    return db


async def _start(db: str, day: str, week: float, resets_at: int = LATER) -> None:
    await claude_use.save_day_start(
        SettingsRepository(db), claude_use.DayStart(day, week, resets_at)
    )


# -- the line itself ---------------------------------------------------------------


class TestLine:
    def test_week_today_and_five_hour(self) -> None:
        line = claude_use.claude_line(week=0.61, today=0.18, five_hour=0.34)
        assert line == "Claude: week 61% (today +18%) · 5-hour 34%"

    def test_float_noise_rounds_to_the_shown_numbers(self) -> None:
        line = claude_use.claude_line(week=0.61, today=0.61 - 0.43, five_hour=0.34)
        assert "(today +18%)" in line

    def test_week_at_72_is_a_bold_warning(self) -> None:
        line = claude_use.claude_line(week=0.72, today=0.05, five_hour=0.34)
        assert line.startswith("**⚠️ Claude at 72% of the week**")
        assert "(today +5%)" in line and "5-hour 34%" in line

    def test_week_at_69_is_not_a_warning(self) -> None:
        line = claude_use.claude_line(week=0.69, today=0.05, five_hour=0.34)
        assert line == "Claude: week 69% (today +5%) · 5-hour 34%"
        assert "⚠️" not in line and "**" not in line

    def test_five_hour_at_70_is_a_warning_too(self) -> None:
        line = claude_use.claude_line(week=0.40, today=0.10, five_hour=0.70)
        assert line.startswith("**⚠️ Claude at 70% of the 5-hour limit**")
        assert "week 40% (today +10%)" in line

    def test_only_what_is_known(self) -> None:
        assert claude_use.claude_line(week=None, today=None, five_hour=0.34) == (
            "Claude: 5-hour 34%"
        )
        assert claude_use.claude_line(week=0.5, today=None, five_hour=None) == "Claude: week 50%"
        assert claude_use.claude_line(week=None, today=None, five_hour=None) == ""

    def test_busy_project_note(self) -> None:
        line = claude_use.claude_line(week=0.5, today=0.1, five_hour=None, busy="Blue Harbor")
        assert line == "Claude: week 50% (today +10%) · Blue Harbor using a lot more than usual"

    def test_busy_project_name_cannot_add_formatting(self) -> None:
        line = claude_use.claude_line(week=0.5, today=0.1, five_hour=None, busy="a*b_[c](x)")
        assert "a\\*b\\_\\[c\\]\\(x\\)" in line


class TestDayKey:
    def test_day_starts_at_six_am(self) -> None:
        assert claude_use.day_key(datetime(2026, 12, 9, 5, 59).astimezone()) == "2026-12-08"
        assert claude_use.day_key(datetime(2026, 12, 9, 6, 0).astimezone()) == "2026-12-09"


# -- the line from the saved limits -------------------------------------------------


class TestFromSavedLimits:
    async def test_today_share_from_the_day_start_reading(self, tmp_path: Path) -> None:
        db = await _usage_db(tmp_path, {"seven_day": 0.61, "five_hour": 0.34})
        await _start(db, claude_use.day_key(NOW), 0.43)
        line = await claude_use.jog_line(db_path=db, logs_root=None, now=NOW)
        assert line == "Claude: week 61% (today +18%) · 5-hour 34%"

    async def test_first_reply_of_the_day_keeps_the_reading(self, tmp_path: Path) -> None:
        db = await _usage_db(tmp_path, {"seven_day": 0.43})
        await _start(db, "2026-12-08", 0.30)  # yesterday's start
        assert await claude_use.jog_line(db_path=db, logs_root=None, now=NOW) == (
            "Claude: week 43% (today +0%)"
        )
        await UsageStatsRepository(db).upsert(RateLimitInfo("seven_day", "allowed", 0.61, LATER))
        later = NOW + timedelta(hours=2)
        assert await claude_use.jog_line(db_path=db, logs_root=None, now=later) == (
            "Claude: week 61% (today +18%)"
        )

    async def test_new_week_counts_from_zero(self, tmp_path: Path) -> None:
        db = await _usage_db(tmp_path, {"seven_day": 0.05}, resets_at=LATER + 7 * 86400)
        await _start(db, claude_use.day_key(NOW), 0.90, resets_at=LATER)
        line = await claude_use.jog_line(db_path=db, logs_root=None, now=NOW)
        assert line == "Claude: week 5% (today +5%)"

    async def test_window_already_reset_is_left_out(self, tmp_path: Path) -> None:
        db = await _usage_db(tmp_path, {"five_hour": 0.9}, resets_at=int(NOW.timestamp()) - 60)
        assert await claude_use.jog_line(db_path=db, logs_root=None, now=NOW) == ""

    async def test_no_rows_no_line(self, tmp_path: Path) -> None:
        db = await _usage_db(tmp_path, {})
        assert await claude_use.jog_line(db_path=db, logs_root=None, now=NOW) == ""

    async def test_missing_database_no_line_and_no_file_made(self, tmp_path: Path) -> None:
        db = tmp_path / "nothing.db"
        assert await claude_use.jog_line(db_path=str(db), logs_root=None, now=NOW) == ""
        assert not db.exists()

    async def test_broken_database_no_line(self, tmp_path: Path) -> None:
        db = tmp_path / "sessions.db"
        db.write_text("not a database")
        assert await claude_use.jog_line(db_path=str(db), logs_root=None, now=NOW) == ""


# -- on the Jog card ----------------------------------------------------------------


@pytest.fixture
def jog_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CCDB_JOG_CLAUDE_USE", "on")
    monkeypatch.setenv("CCDB_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("CCDB_CLAUDE_USE_LOGS", str(tmp_path / "no-logs"))
    return tmp_path


async def _jog_text(tmp_path: Path) -> tuple[JogFacts, str]:
    settings = JogSettings(deck_home=None, deck_url=None, deck_phone_url=None)
    work = tmp_path / "work" / "acme-email"
    work.mkdir(parents=True, exist_ok=True)
    facts = await gather_jog_facts(settings, working_dir=str(work), card=None, asks_question=False)
    notice = build_jog_notice(facts, level=NoticeLevel.INFO, footer="")
    return facts, notice.body or ""


class TestOnJog:
    async def test_jog_shows_the_line(self, jog_env: Path) -> None:
        resets = int(time.time()) + 3 * 86400
        db = await _usage_db(jog_env, {"seven_day": 0.61, "five_hour": 0.34}, resets_at=resets)
        today = claude_use.day_key(datetime.now().astimezone())
        await _start(db, today, 0.43, resets_at=resets)
        _, body = await _jog_text(jog_env)
        assert "Claude: week 61% (today +18%) · 5-hour 34%" in body

    async def test_jog_warns_at_72_not_at_69(self, jog_env: Path) -> None:
        resets = int(time.time()) + 3 * 86400
        db = await _usage_db(jog_env, {"seven_day": 0.72}, resets_at=resets)
        _, body = await _jog_text(jog_env)
        assert "**⚠️ Claude at 72% of the week**" in body
        await UsageStatsRepository(db).upsert(RateLimitInfo("seven_day", "allowed", 0.69, resets))
        _, body = await _jog_text(jog_env)
        assert "Claude: week 69%" in body and "⚠️" not in body

    async def test_no_rows_no_line_no_error(self, jog_env: Path) -> None:
        await _usage_db(jog_env, {})
        facts, body = await _jog_text(jog_env)
        assert facts.claude_use == ""
        assert "Claude" not in body

    async def test_no_database_at_all(self, jog_env: Path) -> None:
        facts, body = await _jog_text(jog_env)
        assert facts.claude_use == "" and "Claude" not in body

    async def test_off_by_default(self, jog_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CCDB_JOG_CLAUDE_USE")
        await _usage_db(jog_env, {"seven_day": 0.72}, resets_at=int(time.time()) + 86400)
        facts, body = await _jog_text(jog_env)
        assert facts.claude_use == "" and "Claude" not in body

    def test_line_survives_a_card_that_has_to_be_trimmed(self) -> None:
        facts = JogFacts(
            folder="x",
            about="a" * 3000,
            goal="g",
            now="n" * 3000,
            last="",
            next="",
            waiting=None,
            asks_question=False,
            deck_url=None,
            deck_phone_url=None,
            busy=tuple(f"project {i} " + "b" * 80 for i in range(60)),
            claude_use="**⚠️ Claude at 72% of the week** (today +5%)",
        )
        assert "**⚠️ Claude at 72% of the week** (today +5%)" in fit_body(facts)


# -- a project using far more than normal -------------------------------------------


def _log(root: Path, project: Path, name: str, days: dict[int, int], *, now: datetime) -> Path:
    """One session log: ``days`` maps days-before-``now`` to fresh tokens that day."""
    folder = root / str(project).replace("/", "-")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.jsonl"
    lines = [json.dumps({"type": "summary", "summary": "x"})]
    for ago, tokens in sorted(days.items(), reverse=True):
        when = (now - timedelta(days=ago)).replace(hour=12).astimezone()
        message = {
            "id": f"{name}-{ago}",
            "role": "assistant",
            "usage": {
                "input_tokens": 0,
                "cache_creation_input_tokens": tokens - tokens // 4,
                "cache_read_input_tokens": 99_000_000,  # cheap re-reads are not counted
                "output_tokens": tokens // 4,
            },
        }
        entry = {"type": "assistant", "cwd": str(project), "timestamp": when.isoformat()}
        # The CLI writes one line per content block, all with the same message id.
        lines += [json.dumps({**entry, "message": message})] * 2
    path.write_text("\n".join(lines) + "\n")
    return path


def _history(today_tokens: int) -> dict[int, int]:
    return {0: today_tokens, **{ago: 1_000_000 for ago in range(1, 15)}}


class TestFarAboveNormal:
    def test_three_times_normal_adds_the_note(self, tmp_path: Path) -> None:
        logs, blue_harbor = tmp_path / "logs", tmp_path / "work" / "blue-harbor"
        _log(logs, blue_harbor, "s1", _history(3_000_000), now=NOW)
        _log(logs, tmp_path / "work" / "acme", "s2", _history(1_000_000), now=NOW)
        busy = claude_use.refresh_history(logs, tmp_path / "state.json", NOW)
        assert busy == ("blue-harbor",)

    def test_one_and_a_half_times_normal_does_not(self, tmp_path: Path) -> None:
        logs = tmp_path / "logs"
        _log(logs, tmp_path / "work" / "blue-harbor", "s1", _history(1_500_000), now=NOW)
        assert claude_use.refresh_history(logs, tmp_path / "state.json", NOW) == ()

    def test_new_project_without_a_normal_yet_is_not_flagged(self, tmp_path: Path) -> None:
        logs = tmp_path / "logs"
        _log(logs, tmp_path / "work" / "brand-new", "s1", {0: 9_000_000, 1: 100}, now=NOW)
        assert claude_use.refresh_history(logs, tmp_path / "state.json", NOW) == ()

    def test_tiny_project_tripling_is_not_flagged(self, tmp_path: Path) -> None:
        logs = tmp_path / "logs"
        days = {0: 30_000, **{ago: 10_000 for ago in range(1, 15)}}
        _log(logs, tmp_path / "work" / "tiny", "s1", days, now=NOW)
        assert claude_use.refresh_history(logs, tmp_path / "state.json", NOW) == ()

    def test_sessions_of_one_project_add_up(self, tmp_path: Path) -> None:
        logs, blue_harbor = tmp_path / "logs", tmp_path / "work" / "blue-harbor"
        _log(logs, blue_harbor, "s1", _history(1_500_000), now=NOW)
        _log(logs, blue_harbor, "s2", {0: 1_500_000}, now=NOW)
        assert claude_use.refresh_history(logs, tmp_path / "state.json", NOW) == ("blue-harbor",)

    def test_second_read_only_reads_what_was_added(self, tmp_path: Path) -> None:
        logs, state = tmp_path / "logs", tmp_path / "state.json"
        path = _log(logs, tmp_path / "work" / "blue-harbor", "s1", _history(1_000_000), now=NOW)
        assert claude_use.refresh_history(logs, state, NOW) == ()
        saved = json.loads(state.read_text())
        assert saved["files"][str(path)]["at"] == path.stat().st_size
        entry = {
            "type": "assistant",
            "cwd": str(tmp_path / "work" / "blue-harbor"),
            "timestamp": NOW.isoformat(),
            "message": {"id": "late", "usage": {"cache_creation_input_tokens": 2_500_000}},
        }
        with path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
        assert claude_use.refresh_history(logs, state, NOW) == ("blue-harbor",)

    def test_half_written_last_line_waits_for_the_rest(self, tmp_path: Path) -> None:
        logs, state = tmp_path / "logs", tmp_path / "state.json"
        path = _log(logs, tmp_path / "work" / "blue-harbor", "s1", _history(1_000_000), now=NOW)
        size = path.stat().st_size
        with path.open("a") as fh:
            fh.write('{"type": "assistant", "cwd": "x", "mess')
        claude_use.refresh_history(logs, state, NOW)
        assert json.loads(state.read_text())["files"][str(path)]["at"] == size

    def test_old_logs_are_skipped(self, tmp_path: Path) -> None:
        logs, state = tmp_path / "logs", tmp_path / "state.json"
        path = _log(logs, tmp_path / "work" / "blue-harbor", "s1", _history(3_000_000), now=NOW)
        old = (NOW - timedelta(days=20)).timestamp()
        os.utime(path, (old, old))
        assert claude_use.refresh_history(logs, state, NOW) == ()
        assert json.loads(state.read_text())["files"] == {}

    def test_missing_logs_folder(self, tmp_path: Path) -> None:
        assert claude_use.refresh_history(tmp_path / "nope", tmp_path / "s.json", NOW) == ()

    def test_unreadable_state_starts_fresh(self, tmp_path: Path) -> None:
        logs, state = tmp_path / "logs", tmp_path / "state.json"
        state.write_text("{broken")
        _log(logs, tmp_path / "work" / "blue-harbor", "s1", _history(3_000_000), now=NOW)
        assert claude_use.refresh_history(logs, state, NOW) == ("blue-harbor",)

    def test_project_label_plain_words_and_crew(self) -> None:
        assert claude_use.project_label("blue-harbor") == "Blue Harbor"
        assert (
            claude_use.project_label("blue-harbor", {"blue-harbor": "vega"}) == "Blue Harbor (Vega)"
        )
        assert claude_use.project_label("acme_email") == "Acme Email"


class TestBusyNoteOnTheLine:
    async def test_note_joins_the_line_after_a_read(self, tmp_path: Path) -> None:
        logs, state = tmp_path / "logs", tmp_path / "state.json"
        _log(logs, tmp_path / "work" / "blue-harbor", "s1", _history(3_000_000), now=NOW)
        claude_use.refresh_history(logs, state, NOW)
        db = await _usage_db(tmp_path, {"seven_day": 0.61})
        await _start(db, claude_use.day_key(NOW), 0.43)
        line = await claude_use.jog_line(
            db_path=db, logs_root=logs, state_path=state, now=NOW, crews={"blue-harbor": "vega"}
        )
        shown = line.replace("\\(", "(").replace("\\)", ")")  # Discord hides the escapes
        assert (
            shown
            == "Claude: week 61% (today +18%) · Blue Harbor (Vega) using a lot more than usual"
        )

    async def test_render_never_waits_for_the_log_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started = threading.Event()
        release = threading.Event()

        def slow_read(root: Path, state: Path, now: datetime) -> tuple[str, ...]:
            started.set()
            release.wait(5)
            return ("blue-harbor",)

        monkeypatch.setattr(claude_use, "_read_history", slow_read)
        db = await _usage_db(tmp_path, {"seven_day": 0.61})
        logs, state = tmp_path / "logs", tmp_path / "state.json"
        began = time.perf_counter()
        line = await claude_use.jog_line(db_path=db, logs_root=logs, state_path=state, now=NOW)
        took = time.perf_counter() - began
        try:
            assert started.wait(2), "the log read should start in the background"
            assert took < 0.2
            assert "using a lot more" not in line  # nothing read yet: no note
            # A second render while the read runs starts no second read.
            await claude_use.jog_line(db_path=db, logs_root=logs, state_path=state, now=NOW)
        finally:
            release.set()
            assert claude_use.wait_for_history(logs, state, 5)
        line = await claude_use.jog_line(db_path=db, logs_root=logs, state_path=state, now=NOW)
        assert line.endswith("Blue Harbor using a lot more than usual")

    async def test_a_note_from_yesterday_is_not_shown(self, tmp_path: Path) -> None:
        logs, state = tmp_path / "logs", tmp_path / "state.json"
        _log(logs, tmp_path / "work" / "blue-harbor", "s1", _history(3_000_000), now=NOW)
        claude_use.refresh_history(logs, state, NOW)
        db = await _usage_db(tmp_path, {"seven_day": 0.61}, resets_at=LATER + 86400)
        tomorrow = NOW + timedelta(days=1)
        line = await claude_use.jog_line(db_path=db, logs_root=logs, state_path=state, now=tomorrow)
        assert "using a lot more" not in line
        claude_use.wait_for_history(logs, state, 5)


# -- saving the limits in real use --------------------------------------------------

#: What CLI 2.1.332 sent on 9 Dec 2026 (one tiny probe run): no top-level utilization.
REAL_EVENT = {
    "type": "rate_limit_event",
    "rate_limit_info": {
        "status": "allowed",
        "resetsAt": 1797152400,
        "rateLimitType": "seven_day",
        "overageStatus": "rejected",
        "isUsingOverage": False,
        "unifiedWindows": {
            "seven_day": {"utilization": 0.14, "resetsAt": 1797152400, "status": "allowed"}
        },
    },
}


class TestReadingTheLimits:
    def test_real_event_reads_the_window_numbers(self) -> None:
        event = parse_line(json.dumps(REAL_EVENT))
        assert event is not None and event.rate_limit_info is not None
        assert event.rate_limit_info.utilization == pytest.approx(0.14)
        assert event.rate_limit_windows == (
            RateLimitInfo("seven_day", "allowed", 0.14, 1797152400, False),
        )

    def test_both_windows_are_read(self) -> None:
        data = json.loads(json.dumps(REAL_EVENT))
        data["rate_limit_info"]["unifiedWindows"]["five_hour"] = {
            "utilization": 0.34,
            "resetsAt": 1797000000,
        }
        event = parse_line(json.dumps(data))
        assert event is not None
        assert {w.rate_limit_type: w.utilization for w in event.rate_limit_windows or ()} == {
            "seven_day": 0.14,
            "five_hour": 0.34,
        }

    def test_older_cli_top_level_number_still_read(self) -> None:
        line = {
            "type": "rate_limit_event",
            "rate_limit_info": {
                "status": "allowed",
                "rateLimitType": "five_hour",
                "utilization": 0.61,
                "resetsAt": 1234567890,
            },
        }
        event = parse_line(json.dumps(line))
        assert event is not None
        assert event.rate_limit_windows == (
            RateLimitInfo("five_hour", "allowed", 0.61, 1234567890, False),
        )

    def test_event_without_any_number_saves_nothing(self) -> None:
        line = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}}
        event = parse_line(json.dumps(line))
        assert event is not None and event.rate_limit_windows == ()


def _processor(usage_repo: UsageStatsRepository):  # type: ignore[no-untyped-def]
    from claude_discord.cogs.event_processor import EventProcessor
    from claude_discord.cogs.run_config import RunConfig

    thread = MagicMock(spec=discord.Thread)
    thread.id = 1
    thread.send = AsyncMock()
    config = RunConfig(
        thread=thread,
        runner=MagicMock(),
        repo=None,
        prompt="hi",
        session_id=None,
        usage_repo=usage_repo,
    )
    return EventProcessor(config)


class TestSavingTheLimits:
    async def test_each_window_is_saved(self, tmp_path: Path) -> None:
        db = await _usage_db(tmp_path, {})
        repo = UsageStatsRepository(db)
        data = json.loads(json.dumps(REAL_EVENT))
        data["rate_limit_info"]["unifiedWindows"]["five_hour"] = {
            "utilization": 0.34,
            "resetsAt": 1797000000,
        }
        event = parse_line(json.dumps(data))
        assert event is not None
        await _processor(repo).process(event)
        saved = {r.rate_limit_type: r.utilization for r in await repo.get_latest()}
        assert saved == {"five_hour": 0.34, "seven_day": 0.14}

    async def test_event_without_numbers_keeps_the_last_reading(self, tmp_path: Path) -> None:
        db = await _usage_db(tmp_path, {"seven_day": 0.61})
        repo = UsageStatsRepository(db)
        event = parse_line(
            json.dumps(
                {
                    "type": "rate_limit_event",
                    "rate_limit_info": {"status": "allowed", "rateLimitType": "seven_day"},
                }
            )
        )
        assert event is not None
        await _processor(repo).process(event)
        assert [r.utilization for r in await repo.get_latest()] == [0.61]

    async def test_hand_made_event_still_saved(self, tmp_path: Path) -> None:
        db = await _usage_db(tmp_path, {})
        repo = UsageStatsRepository(db)
        event = StreamEvent(
            message_type=MessageType.RATE_LIMIT_EVENT,
            rate_limit_info=RateLimitInfo("five_hour", "allowed", 0.5, 123),
        )
        await _processor(repo).process(event)
        assert [r.utilization for r in await repo.get_latest()] == [0.5]


class _StubStatus:
    _stall_hard = 300

    async def set_queued(self) -> None:
        return None

    async def set_thinking(self) -> None:
        return None


async def test_chat_runs_get_the_usage_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Discord chats saved no Claude limits at all: only Teams passed the store."""
    import claude_discord.cogs.claude_chat as chat_mod
    from claude_discord.cogs.claude_chat import ClaudeChatCog
    from claude_discord.discord_ui.thread_dashboard import ThreadStatusDashboard

    usage_repo = UsageStatsRepository("unused.db")
    repo = MagicMock()
    repo.get = AsyncMock(return_value=None)
    cog = ClaudeChatCog(bot=MagicMock(), repo=repo, runner=MagicMock(), usage_repo=usage_repo)
    channel = MagicMock(spec=discord.TextChannel)
    cog._get_dashboard = lambda: ThreadStatusDashboard(channel, owner_id=42)
    cog._prepare_cross_backend_handoff = AsyncMock(return_value=(None, "work"))
    cog._get_current_model = AsyncMock(return_value=None)
    cog._get_allowed_tools = AsyncMock(return_value=None)
    cog._get_current_effort = AsyncMock(return_value=None)
    runner = MagicMock()
    runner.command = "claude"
    cog._build_runner_for_thread = AsyncMock(return_value=runner)
    fake_run = AsyncMock()
    monkeypatch.setattr(chat_mod, "run_claude_with_config", fake_run)
    monkeypatch.setattr(chat_mod, "StatusManager", lambda *a, **k: _StubStatus())
    thread = MagicMock(spec=discord.Thread)
    thread.id = 123
    thread.send = AsyncMock()
    message = MagicMock(spec=discord.Message)
    message.author = SimpleNamespace(id=42, bot=False)

    await cog._run_claude(message, thread, "work", None, chat_only=True)

    assert fake_run.call_args.args[0].usage_repo is usage_repo


async def test_setup_hands_the_usage_store_to_the_chat_cog(tmp_path: Path) -> None:
    from claude_discord.cogs.claude_chat import ClaudeChatCog
    from claude_discord.setup import setup_bridge

    bot = MagicMock()
    bot.loop = MagicMock()
    bot.add_cog = AsyncMock()
    bot.wait_until_ready = AsyncMock()
    runner = MagicMock()
    runner.clone.return_value = runner
    components = await setup_bridge(
        bot,
        runner,
        session_db_path=str(tmp_path / "sessions.db"),
        claude_channel_id=111,
        enable_scheduler=False,
    )
    chat_cog = next(
        call.args[0]
        for call in bot.add_cog.call_args_list
        if isinstance(call.args[0], ClaudeChatCog)
    )
    assert chat_cog._usage_repo is components.usage_repo is not None
