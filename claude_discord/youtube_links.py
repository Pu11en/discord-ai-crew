"""Send videos too big for Discord as unlisted YouTube links.

Behind ``CCDB_YOUTUBE_LINKS`` (off by default). A requested attachment over
10 MB that is a video is uploaded unlisted to the signed-in YouTube channel,
added to one unlisted playlist named after the project folder, and the chat
gets the ``youtu.be`` link. Anything else over the limit gets a plain line
naming the file. Uploads use google-api-python-client's resumable upload
(install the ``youtube`` extra). The Google sign-in is an authorized-user JSON
file named by ``CCDB_YOUTUBE_TOKEN_FILE``; without it the file stays on disk
and the chat gets one notice.
"""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from claude_code_core.frontend import ConversationSurface, Notice, NoticeLevel

logger = logging.getLogger(__name__)

MAX_DISCORD_BYTES = 10 * 1024 * 1024
_ON = {"1", "true", "yes", "on"}
_SCOPES = ["https://www.googleapis.com/auth/youtube"]
_UNLISTED = {"privacyStatus": "unlisted"}


class UploadError(RuntimeError):
    """The upload did not end as a usable unlisted video."""


class Uploader(Protocol):
    def upload(self, path: Path, title: str, playlist_title: str) -> str: ...


def enabled() -> bool:
    return os.environ.get("CCDB_YOUTUBE_LINKS", "").strip().lower() in _ON


def is_oversize(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > MAX_DISCORD_BYTES
    except OSError:
        return False


def plain_title(path: Path) -> str:
    """The file name the chat chose, read as words: ``team-recap_v2.mp4`` -> ``team recap v2``."""
    return re.sub(r"[\s_\-.]+", " ", path.stem).strip() or path.name


def _is_video(path: Path) -> bool:
    kind, _ = mimetypes.guess_type(path.name)
    return bool(kind and kind.startswith("video/"))


class YouTubeUploader:
    """Uploads through a YouTube Data API v3 client (``googleapiclient`` ``build``)."""

    def __init__(self, client: Any, media: Callable[[Path], Any] | None = None) -> None:
        self._client = client
        self._media = media or _resumable_media

    def upload(self, path: Path, title: str, playlist_title: str) -> str:
        request = self._client.videos().insert(
            part="snippet,status",
            body={"snippet": {"title": title}, "status": dict(_UNLISTED)},
            media_body=self._media(path),
        )
        response = None
        while response is None:
            _, response = request.next_chunk()
        privacy = response.get("status", {}).get("privacyStatus")
        if privacy != "unlisted":
            raise UploadError(f"YouTube kept the video {privacy or 'without a privacy setting'}")
        video_id = str(response["id"])
        playlist_id = self._playlist(playlist_title)
        self._client.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {"kind": "youtube#video", "videoId": video_id},
                }
            },
        ).execute()
        return video_id

    def _playlist(self, title: str) -> str:
        for item in (
            self._client.playlists()
            .list(part="snippet,status", mine=True, maxResults=50)
            .execute()
            .get("items", [])
        ):
            # Only an unlisted playlist counts; a public one with the same name is left alone.
            if (
                item.get("snippet", {}).get("title") == title
                and item.get("status", {}).get("privacyStatus") == "unlisted"
            ):
                return str(item["id"])
        created = (
            self._client.playlists()
            .insert(
                part="snippet,status",
                body={"snippet": {"title": title}, "status": dict(_UNLISTED)},
            )
            .execute()
        )
        return str(created["id"])


def _resumable_media(path: Path) -> Any:
    from googleapiclient.http import MediaFileUpload  # type: ignore[import-not-found]

    kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return MediaFileUpload(str(path), mimetype=kind, chunksize=-1, resumable=True)


def make_uploader() -> Uploader | None:
    """Return the real uploader, or None when there is no Google sign-in yet."""
    token_file = os.environ.get("CCDB_YOUTUBE_TOKEN_FILE", "").strip()
    if not token_file or not Path(token_file).is_file():
        return None
    try:
        from google.oauth2.credentials import Credentials  # type: ignore[import-not-found]
        from googleapiclient.discovery import build  # type: ignore[import-not-found]
    except ImportError:
        logger.warning("YouTube links need the 'youtube' extra installed")
        return None
    credentials = Credentials.from_authorized_user_file(token_file, _SCOPES)  # type: ignore[no-untyped-call]
    client = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    return YouTubeUploader(client)


async def deliver_oversize(surface: ConversationSurface, path: Path, project: str) -> None:
    """Handle one file over Discord's limit: a link, a plain line, or one notice."""
    if not _is_video(path):
        await surface.send_text(f"{path.name} is too big to send here (over 10 MB).")
        return
    title = plain_title(path)
    try:
        uploader = make_uploader()
    except Exception as exc:  # a bad sign-in file must not leak its contents
        logger.warning("YouTube sign-in could not be read (%s)", type(exc).__name__)
        uploader = None
    if uploader is None:
        await _kept(surface, path, "YouTube isn't signed in yet.")
        return
    try:
        video_id = await asyncio.to_thread(uploader.upload, path, title, project)
    except Exception as exc:
        logger.warning("YouTube upload of %s failed (%s)", path.name, type(exc).__name__)
        await _kept(surface, path, "The YouTube upload didn't work.")
        return
    await surface.send_text(f"🎬 {title}: https://youtu.be/{video_id}")


async def _kept(surface: ConversationSurface, path: Path, why: str) -> None:
    await surface.send_notice(
        Notice(
            level=NoticeLevel.WARNING,
            title="Video too big for Discord",
            body=f"{why} {path.name} is over 10 MB, so it stays saved on the computer.",
        )
    )
