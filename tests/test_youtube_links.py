"""Big videos reach the chat as an unlisted YouTube link, not a silent drop."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from claude_code_core.frontend import Notice, OutboundFile
from claude_discord import youtube_links
from claude_discord.attachment_outbox import deliver_pending

BIG = youtube_links.MAX_DISCORD_BYTES + 1
TOKEN = "ya29.SECRET-ACCESS-TOKEN"
REFRESH = "1//SECRET-REFRESH-TOKEN"


class FakeSurface:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.notices: list[Notice] = []
        self.files: list[OutboundFile] = []

    async def send_text(self, text: str) -> str | None:
        self.texts.append(text)
        return None

    async def send_notice(self, notice: Notice) -> str | None:
        self.notices.append(notice)
        return None

    async def deliver_files(self, files: Any) -> None:
        self.files.extend(files)


class FakeUploader:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, str, str]] = []

    def upload(self, path: Path, title: str, playlist_title: str) -> str:
        self.calls.append((path, title, playlist_title))
        return "abc123"


def _big(path: Path) -> Path:
    with path.open("wb") as stream:
        stream.truncate(BIG)
    return path


def _marker(project: Path, *files: Path) -> Path:
    marker = project / ".ccdb-attachments"
    marker.write_text("".join(f"{f}\n" for f in files), encoding="utf-8")
    return marker


@pytest.fixture
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "acme-email"
    folder.mkdir()
    return folder


@pytest.fixture
def flag_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_YOUTUBE_LINKS", "on")


@pytest.mark.usefixtures("flag_on")
async def test_big_video_becomes_unlisted_link(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uploader = FakeUploader()
    monkeypatch.setattr(youtube_links, "make_uploader", lambda: uploader)
    video = _big(project / "team-meeting_recap.mp4")
    surface = FakeSurface()

    await deliver_pending(surface, _marker(project, video))  # type: ignore[arg-type]

    assert uploader.calls == [(video, "team meeting recap", "acme-email")]
    assert surface.files == []
    assert surface.texts == ["🎬 team meeting recap: https://youtu.be/abc123"]
    assert not (project / ".ccdb-attachments.pending").exists()


@pytest.mark.usefixtures("flag_on")
async def test_big_non_video_gets_plain_too_big_line(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uploader = FakeUploader()
    monkeypatch.setattr(youtube_links, "make_uploader", lambda: uploader)
    archive = _big(project / "backup.zip")
    small = project / "notes.txt"
    small.write_text("hi", encoding="utf-8")
    surface = FakeSurface()

    await deliver_pending(surface, _marker(project, archive, small))  # type: ignore[arg-type]

    assert uploader.calls == []
    assert surface.texts == ["backup.zip is too big to send here (over 10 MB)."]
    assert [f.display_name for f in surface.files] == ["notes.txt"]


@pytest.mark.usefixtures("flag_on")
async def test_missing_credentials_keep_file_and_give_one_notice(
    project: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("CCDB_YOUTUBE_TOKEN_FILE", raising=False)
    video = _big(project / "demo.mov")
    surface = FakeSurface()

    with caplog.at_level(logging.DEBUG):
        await deliver_pending(surface, _marker(project, video))  # type: ignore[arg-type]

    assert video.exists()
    assert len(surface.notices) == 1
    assert "demo.mov" in (surface.notices[0].body or "")
    assert surface.texts == []
    assert surface.files == []


async def test_flag_off_leaves_delivery_unchanged(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CCDB_YOUTUBE_LINKS", raising=False)
    called: list[bool] = []
    monkeypatch.setattr(youtube_links, "make_uploader", lambda: called.append(True))
    video = _big(project / "demo.mp4")
    surface = FakeSurface()

    await deliver_pending(surface, _marker(project, video))  # type: ignore[arg-type]

    assert called == []
    assert [f.path for f in surface.files] == [str(video)]
    assert surface.texts == []


# --- the real uploader against a fake YouTube client -------------------------


class _Request:
    def __init__(self, response: dict[str, Any], chunks: int = 1) -> None:
        self._response = response
        self._chunks = chunks

    def execute(self) -> dict[str, Any]:
        return self._response

    def next_chunk(self) -> tuple[None, dict[str, Any] | None]:
        self._chunks -= 1
        return None, (self._response if self._chunks <= 0 else None)


class _Collection:
    def __init__(self, client: FakeClient, kind: str) -> None:
        self.client = client
        self.kind = kind

    def insert(self, **kwargs: Any) -> _Request:
        self.client.requests.append((self.kind, "insert", kwargs))
        if self.kind == "videos":
            status = kwargs["body"]["status"]["privacyStatus"]
            return _Request({"id": "vid1", "status": {"privacyStatus": status}}, chunks=2)
        if self.kind == "playlists":
            return _Request({"id": "pl-new"})
        return _Request({"id": "item1"})

    def list(self, **kwargs: Any) -> _Request:
        self.client.requests.append((self.kind, "list", kwargs))
        return _Request({"items": self.client.existing})


class FakeClient:
    def __init__(self, playlists: list[dict[str, Any]] | None = None) -> None:
        self.requests: list[tuple[str, str, dict[str, Any]]] = []
        self.existing = playlists or []

    def videos(self) -> _Collection:
        return _Collection(self, "videos")

    def playlists(self) -> _Collection:
        return _Collection(self, "playlists")

    def playlistItems(self) -> _Collection:  # noqa: N802 - Google's name
        return _Collection(self, "playlistItems")


def test_every_upload_request_sets_unlisted(tmp_path: Path) -> None:
    client = FakeClient()
    uploader = youtube_links.YouTubeUploader(client, media=lambda path: f"media:{path}")
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"x")

    assert uploader.upload(video, "demo", "acme-email") == "vid1"

    inserts = [(kind, kw) for kind, verb, kw in client.requests if verb == "insert"]
    assert [kind for kind, _ in inserts] == ["videos", "playlists", "playlistItems"]
    for kind, kw in inserts[:2]:
        assert kw["body"]["status"]["privacyStatus"] == "unlisted", kind
    assert inserts[0][1]["media_body"] == f"media:{video}"
    assert inserts[0][1]["body"]["snippet"]["title"] == "demo"
    assert inserts[1][1]["body"]["snippet"]["title"] == "acme-email"
    assert inserts[2][1]["body"]["snippet"]["playlistId"] == "pl-new"


def test_existing_project_playlist_is_reused(tmp_path: Path) -> None:
    client = FakeClient(
        [
            {
                "id": "pl-old",
                "snippet": {"title": "acme-email"},
                "status": {"privacyStatus": "unlisted"},
            }
        ]
    )
    uploader = youtube_links.YouTubeUploader(client, media=lambda path: path)
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"x")

    uploader.upload(video, "demo", "acme-email")

    kinds = [kind for kind, verb, _ in client.requests if verb == "insert"]
    assert kinds == ["videos", "playlistItems"]
    assert client.requests[-1][2]["body"]["snippet"]["playlistId"] == "pl-old"


def test_upload_that_is_not_unlisted_is_refused(tmp_path: Path) -> None:
    class PublicClient(FakeClient):
        def videos(self) -> _Collection:
            collection = _Collection(self, "videos")
            collection.insert = lambda **kw: _Request(  # type: ignore[method-assign]
                {"id": "v", "status": {"privacyStatus": "private"}}
            )
            return collection

    uploader = youtube_links.YouTubeUploader(PublicClient(), media=lambda path: path)
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"x")

    with pytest.raises(youtube_links.UploadError):
        uploader.upload(video, "demo", "acme-email")


@pytest.mark.usefixtures("flag_on")
async def test_failed_upload_logs_no_token(
    project: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    token_file = project.parent / "youtube-token.json"
    token_file.write_text(
        json.dumps({"token": TOKEN, "refresh_token": REFRESH, "client_secret": "S3CRET"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("CCDB_YOUTUBE_TOKEN_FILE", str(token_file))

    class Broken:
        def upload(self, path: Path, title: str, playlist_title: str) -> str:
            raise RuntimeError("quota exceeded")

    monkeypatch.setattr(youtube_links, "make_uploader", lambda: Broken())
    video = _big(project / "demo.mp4")
    surface = FakeSurface()

    with caplog.at_level(logging.DEBUG):
        await deliver_pending(surface, _marker(project, video))  # type: ignore[arg-type]

    assert video.exists()
    assert len(surface.notices) == 1
    assert TOKEN not in caplog.text
    assert REFRESH not in caplog.text
    assert "S3CRET" not in caplog.text


def test_make_uploader_without_token_file_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CCDB_YOUTUBE_TOKEN_FILE", raising=False)
    assert youtube_links.make_uploader() is None
    monkeypatch.setenv("CCDB_YOUTUBE_TOKEN_FILE", "/nonexistent/token.json")
    assert youtube_links.make_uploader() is None


def test_public_playlist_with_project_name_is_not_used(tmp_path: Path) -> None:
    public = {
        "id": "pl-pub",
        "snippet": {"title": "acme-email"},
        "status": {"privacyStatus": "public"},
    }
    client = FakeClient([public])
    uploader = youtube_links.YouTubeUploader(client, media=lambda path: path)
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"x")

    uploader.upload(video, "demo", "acme-email")

    lists = [kw for kind, verb, kw in client.requests if verb == "list"]
    assert "status" in lists[0]["part"]
    inserts = [(kind, kw) for kind, verb, kw in client.requests if verb == "insert"]
    assert [kind for kind, _ in inserts] == ["videos", "playlists", "playlistItems"]
    assert inserts[1][1]["body"]["status"]["privacyStatus"] == "unlisted"
    assert inserts[2][1]["body"]["snippet"]["playlistId"] == "pl-new"
