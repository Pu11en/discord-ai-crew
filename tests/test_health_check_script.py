"""Regression tests for the self-healing service health check."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "health-check.sh"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="Linux ops script: bash shebang stubs and executable bits"
)


def _command(path: Path, name: str, body: str) -> None:
    command = path / name
    command.write_text(f"#!/bin/bash\n{body}\n")
    command.chmod(0o755)


def _run(tmp_path: Path, response: str, curl_status: int = 0) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "systemctl-calls"
    _command(bin_dir, "curl", f"printf '%s' '{response}'\nexit {curl_status}")
    _command(bin_dir, "systemctl", f'printf "%s\\n" "$*" >> "{calls}"')
    return subprocess.run(
        [str(SCRIPT)],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "CCDB_HEALTH_RETRIES": "1",
            "CCDB_HEALTH_RETRY_DELAY": "0",
            "CCDB_SERVICE": "ebi-agent-chat-relay.service",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_healthy_service_is_left_running(tmp_path: Path) -> None:
    result = _run(tmp_path, '{"status":"ok"}')

    assert result.returncode == 0
    assert not (tmp_path / "systemctl-calls").exists()


def test_unhealthy_or_unreachable_service_is_restarted(tmp_path: Path) -> None:
    result = _run(tmp_path, '{"status":"error"}', curl_status=7)

    assert result.returncode == 0
    assert (tmp_path / "systemctl-calls").read_text() == (
        "--user restart ebi-agent-chat-relay.service\n"
    )
    assert "restarting ebi-agent-chat-relay.service" in result.stderr


def test_non_health_json_is_treated_as_unhealthy(tmp_path: Path) -> None:
    result = _run(tmp_path, '{"unrelated":true}')

    assert result.returncode == 0
    assert (tmp_path / "systemctl-calls").exists()


def test_script_is_executable() -> None:
    assert SCRIPT.stat().st_mode & 0o111


# --- Alerts channel pings (CCDB_HEALTH_ALERTS=on) ---------------------------------------------


class FakeService:
    """A fake bot service: its health, restarts and Discord posts are files the stubs use."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.bin = tmp_path / "fake-bin"
        self.bin.mkdir()
        self.state = tmp_path / "state"
        self.posts = tmp_path / "posts"
        self.posts.mkdir()
        self.health = tmp_path / "health"
        self.restart_status = tmp_path / "restart-status"
        self.post_status = tmp_path / "post-status"
        self.up()
        self.restart_status.write_text("0")
        self.post_status.write_text("0")
        # One stub plays both the health endpoint and the Discord API.
        _command(
            self.bin,
            "curl",
            "\n".join(
                [
                    'case "$*" in',
                    "  */channels/*/messages*)",
                    f'    n=$(ls "{self.posts}" | wc -l)',
                    f'    out="{self.posts}/$n"',
                    '    printf "%s\\n" "$@" > "$out.argv"',
                    '    cat > "$out.stdin"',
                    f'    exit "$(cat "{self.post_status}")" ;;',
                    "  *)",
                    f'    cat "{self.health}"',
                    "    exit 0 ;;",
                    "esac",
                ]
            ),
        )
        _command(self.bin, "systemctl", f'exit "$(cat "{self.restart_status}")"')

    def up(self) -> None:
        self.health.write_text('{"status":"ok"}')

    def stop(self) -> None:
        self.health.write_text("")

    def check(self, **extra: str) -> subprocess.CompletedProcess[str]:
        env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "CCDB_HEALTH_RETRIES": "1",
            "CCDB_HEALTH_RETRY_DELAY": "0",
            "CCDB_SERVICE": "ebi-agent-chat-relay.service",
            "CCDB_HEALTH_STATE_DIR": str(self.state),
            "CCDB_ENV_FILE": str(self.root / "missing.env"),
            "CCDB_HEALTH_ALERTS": "on",
            "CCDB_ALERTS_CHANNEL_ID": "555",
            "DISCORD_BOT_TOKEN": "secret-token-xyz",
        }
        env.update(extra)
        return subprocess.run([str(SCRIPT)], env=env, capture_output=True, text=True, timeout=10)

    def messages(self) -> list[str]:
        out = []
        for argv in sorted(self.posts.glob("*.argv"), key=lambda p: int(p.stem)):
            args = argv.read_text().splitlines()
            out.append(args[args.index("--data-binary") + 1])
        return out


def test_two_failed_checks_send_one_down_ping_and_one_back_ping(tmp_path: Path) -> None:
    svc = FakeService(tmp_path)
    svc.check()
    svc.stop()
    svc.check()
    assert svc.messages() == []  # one missed check is not an outage yet
    svc.check()
    svc.check()
    svc.check()
    svc.up()
    svc.check()
    svc.check()

    messages = svc.messages()
    assert len(messages) == 2
    down, back = (json.loads(m)["content"] for m in messages)
    assert down.startswith("**") and "down" in down.splitlines()[0].lower()
    assert back.startswith("**") and "back" in back.splitlines()[0].lower()
    assert len(down.splitlines()) > 1 and len(back.splitlines()) > 1


def test_one_missed_check_fixed_by_restart_sends_nothing(tmp_path: Path) -> None:
    svc = FakeService(tmp_path)
    svc.stop()
    svc.check()
    svc.up()
    svc.check()
    svc.stop()
    svc.check()
    svc.up()
    svc.check()

    assert svc.messages() == []


def test_failed_restart_pings_at_once_and_only_once(tmp_path: Path) -> None:
    svc = FakeService(tmp_path)
    svc.restart_status.write_text("1")
    svc.stop()
    result = svc.check()
    svc.check()

    assert result.returncode == 1
    messages = svc.messages()
    assert len(messages) == 1
    assert "restart" in messages[0].lower()


def test_alerts_are_off_by_default(tmp_path: Path) -> None:
    svc = FakeService(tmp_path)
    svc.stop()
    for _ in range(3):
        svc.check(CCDB_HEALTH_ALERTS="")
    svc.up()
    svc.check(CCDB_HEALTH_ALERTS="")

    assert svc.messages() == []
    assert not svc.state.exists()


def test_bot_token_never_appears_in_command_line(tmp_path: Path) -> None:
    svc = FakeService(tmp_path)
    svc.stop()
    svc.check()
    svc.check()

    argv = (svc.posts / "0.argv").read_text()
    assert "secret-token-xyz" not in argv
    assert "channels/555/messages" in argv
    assert "Authorization: Bot secret-token-xyz" in (svc.posts / "0.stdin").read_text()


def test_failed_post_is_retried_but_never_doubled(tmp_path: Path) -> None:
    svc = FakeService(tmp_path)
    svc.stop()
    svc.post_status.write_text("22")
    svc.check()
    failed = svc.check()  # post fails: Discord did not get it
    svc.post_status.write_text("0")
    svc.check()  # retried and delivered
    svc.check()

    assert "Alerts ping failed" in failed.stderr
    assert len(list(svc.posts.glob("*.argv"))) == 2


def test_settings_can_come_from_env_file(tmp_path: Path) -> None:
    svc = FakeService(tmp_path)
    env_file = tmp_path / "bot.env"
    env_file.write_text(
        "DISCORD_BOT_TOKEN='file-token'\nCCDB_ALERTS_CHANNEL_ID=777\nCCDB_HEALTH_ALERTS=on\n"
    )
    svc.stop()
    for _ in range(2):
        svc.check(
            CCDB_ENV_FILE=str(env_file),
            CCDB_HEALTH_ALERTS="",
            CCDB_ALERTS_CHANNEL_ID="",
            DISCORD_BOT_TOKEN="",
        )

    assert "channels/777/messages" in (svc.posts / "0.argv").read_text()
    assert "Authorization: Bot file-token" in (svc.posts / "0.stdin").read_text()


def test_missing_channel_or_token_skips_ping_without_breaking_restart(tmp_path: Path) -> None:
    svc = FakeService(tmp_path)
    svc.stop()
    for _ in range(2):
        result = svc.check(CCDB_ALERTS_CHANNEL_ID="")

    assert result.returncode == 0
    assert svc.messages() == []
    assert "no alerts channel or bot token" in result.stderr
