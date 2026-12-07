"""Discord's implementation of :class:`ConversationSurface`.

This is a *binding*, not a rewrite. Every behaviour it exposes already
existed — ``StreamingMessageManager`` for live text, ``StatusManager`` for the
emoji reaction, ``LiveToolTimer`` for the elapsed counter, ``send_files`` for
attachments, ``StopView`` for interruption. What is new is that they are now
reachable through vocabulary that names *intents*, so the session machinery
can drive Discord without importing it.

The mapping is the interesting part, because it is where Discord gets to be
Discord:

===================  ========================================================
Intent               How Discord does it
===================  ========================================================
``send_text``        chunked to 2,000 chars, tables rendered to monospace
``send_notice``      a coloured embed — the level picks the colour
``open_activity``    one embed per tool, edited in place on completion, with
                     a live elapsed-time counter while it runs
``set_status``       an emoji reaction on the user's own message, debounced
``prompt_choice``    buttons, or a select menu past four options
``prompt_form``      a modal
``offer_interrupt``  a Stop button that re-posts itself to stay in view
===================  ========================================================

A Teams surface will answer the same calls very differently — folding tool
activity into one card it keeps updating rather than posting an embed each
time — and both are correct. That freedom is the point.

Discord-specific degradations are handled here rather than pushed onto the
caller. ``set_status`` needs a message to react to; when the surface was
built without one (a scheduled run has no user message), it is a no-op rather
than an error.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable, Collection, Sequence
from typing import Any

import discord

from claude_code_core.frontend import (
    ActivitySpec,
    ChoicePrompt,
    FormPrompt,
    Mention,
    Notice,
    NoticeLevel,
    OutboundFile,
    StatusKind,
    SurfaceCapabilities,
    ThreadKey,
)
from claude_code_core.rendering import render_for, wrap_tables_in_fences
from claude_code_core.types import ToolCategory

from .discord_ui.chunker import DISCORD_CAPABILITIES
from .discord_ui.edit_budget import COUNTER_AFTER_SECONDS, budget_for
from .discord_ui.embeds import (
    CATEGORY_ICON,
    COLOR_ERROR,
    COLOR_INFO,
    COLOR_SUCCESS,
    COLOR_TODO,
    COLOR_TOOL,
    tool_result_embed,
    tool_result_preview_embed,
)
from .discord_ui.file_sender import send_file_blobs, send_files
from .discord_ui.prompt_views import ChoiceView, FormModal, check_allowed
from .discord_ui.status import StatusManager
from .discord_ui.streaming_manager import StreamingMessageManager
from .discord_ui.tool_timer import TOOL_TIMER_INTERVAL
from .discord_ui.views import StopView, ToolResultView

logger = logging.getLogger(__name__)

_NOTICE_COLOR: dict[NoticeLevel, int] = {
    NoticeLevel.INFO: COLOR_INFO,
    NoticeLevel.SUCCESS: COLOR_SUCCESS,
    NoticeLevel.WARNING: COLOR_TODO,  # orange
    NoticeLevel.ERROR: COLOR_ERROR,
    NoticeLevel.SUBTLE: COLOR_INFO,
}

# Tool categories map to the icons already used in embeds.py.
_ACTIVITY_ICON = "\U0001f527"  # 🔧


def _as_allowlist(value: object) -> frozenset[int] | None:
    """A real allowlist or nothing.

    Only a concrete container of ints counts. A mock iterates as empty, and
    an empty allowlist refuses everyone — so a test double must read as "no
    allowlist", not as "nobody".
    """
    if not isinstance(value, set | frozenset | list | tuple):
        return None
    ids: list[int] = []
    for item in value:  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(item, int):
            return None
        ids.append(item)
    return frozenset(ids)


def discover_allowed_user_ids(
    thread: discord.Thread | discord.TextChannel,
) -> frozenset[int] | None:
    """The chat cog's allowlist, found through the thread's own client.

    The surface is constructed in several places — ``RunConfig``,
    ``DiscordFrontend``, the context nudge — and a prompt must be bound to
    the allowlist no matter which of them built it. Rather than asking every
    site to remember, the surface walks ``thread → client → ClaudeChatCog``
    once. Anything missing on that path (a channel with no client, a bot
    without the chat cog, a test double) yields ``None``: no allowlist, the
    behaviour before this gate existed.
    """
    state: Any = getattr(thread, "_state", None)
    get_client = getattr(state, "_get_client", None)
    if not callable(get_client):
        return None
    try:
        client: Any = get_client()
    except Exception:  # a client that is not up yet
        return None
    get_cog = getattr(client, "get_cog", None)
    if not callable(get_cog):
        return None
    chat: Any = get_cog("ClaudeChatCog")
    return _as_allowlist(getattr(chat, "_allowed_user_ids", None))


class DiscordActivity:
    """One tool call, shown as an embed that is edited when it finishes."""

    def __init__(
        self,
        message: discord.Message | None,
        spec: ActivitySpec,
        *,
        is_muted: Callable[[], bool] | None = None,
    ) -> None:
        self._message = message
        self._spec = spec
        self._is_muted = is_muted
        self._finished = False
        self._started_at = time.monotonic()
        self._timer = (
            asyncio.create_task(self._run_timer())
            if message is not None and spec.kind == "tool"
            else None
        )

    async def _run_timer(self) -> None:
        """Keep the elapsed counter owned by the Discord adapter.

        Nothing is shown for the first :data:`COUNTER_AFTER_SECONDS`. A counter is
        only information when something is slow — for a call that finishes in
        under a second the number says nothing, and those are the common case, so
        ticking them was most of this thread's edit budget for none of the value.
        A tool that finishes before the delay is cancelled having spent nothing.
        """
        try:
            await asyncio.sleep(COUNTER_AFTER_SECONDS)
            while True:
                elapsed = int(time.monotonic() - self._started_at)
                await self.update(f"⏳ {elapsed}s elapsed...")
                await asyncio.sleep(TOOL_TIMER_INTERVAL)
        except asyncio.CancelledError:
            pass

    def _stop_timer(self) -> None:
        if self._timer is not None and not self._timer.done():
            self._timer.cancel()

    def _muted(self) -> bool:
        return self._is_muted is not None and self._is_muted()

    async def update(self, detail: str) -> None:
        if self._finished or self._message is None or self._muted():
            return
        message = self._message

        async def repaint() -> None:
            # Re-checked at send time, not at submit time: a queued tick can be
            # given its slot *after* the tool finished, and would then repaint
            # "⏳ 30s elapsed" over the completed result.
            if self._finished or self._muted():
                return
            await message.edit(embed=_activity_embed(self._spec, detail))

        with contextlib.suppress(Exception):
            # Through the thread's budget: Discord meters edits per channel, so
            # every counter in this thread is spending the same allowance as the
            # answer text (discord_ui/edit_budget.py).
            await budget_for(message.channel.id).submit(repaint, key=("activity", message.id))

    async def complete(self, result: str | None, *, ok: bool = True) -> None:
        # Idempotent by contract: a session that errors after a tool finished
        # must not take the surface down with it.
        if self._finished:
            return
        self._finished = True
        self._stop_timer()
        if self._message is None or self._muted():
            return
        title = _activity_title(self._spec)
        try:
            content = result or ""
            if len(content.splitlines()) > 1:
                await self._message.edit(
                    embed=tool_result_preview_embed(title, content),
                    view=ToolResultView(title, content),
                )
            else:
                await self._message.edit(embed=tool_result_embed(title, content))
        except Exception:
            logger.warning("Failed to complete Discord activity", exc_info=True)

    async def cancel(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._stop_timer()
        if self._message is None or self._muted():
            return
        if self._spec.kind == "todo":
            with contextlib.suppress(Exception):
                await self._message.delete()
            return
        with contextlib.suppress(Exception):
            await self._message.edit(embed=_activity_embed(self._spec, "cancelled"))


class DiscordStream:
    """Live text, delegated to the existing debounced streaming manager."""

    def __init__(self, manager: StreamingMessageManager) -> None:
        self._manager = manager
        self._finalized = False
        self._result = ""

    @property
    def has_content(self) -> bool:
        return self._manager.has_content

    async def append(self, delta: str) -> None:
        if self._finalized:
            return
        await self._manager.append(delta)

    async def finalize(self, transform: Callable[[str], str] | None = None) -> str:
        if self._finalized:
            return self._result
        self._finalized = True
        if transform is None:
            transform = _prepare_stream_text
        self._result = await self._manager.finalize(transform=transform)
        return self._result


class DiscordInterrupt:
    """The Stop button, wrapped so the protocol does not name discord.ui."""

    def __init__(
        self,
        view: StopView,
        thread: discord.abc.Messageable,
        *,
        is_muted: Callable[[], bool] | None = None,
    ) -> None:
        self._view = view
        self._thread = thread
        self._disabled = False
        self._is_muted = is_muted

    async def bump(self) -> None:
        if self._disabled:
            return
        if self._is_muted is not None and self._is_muted():
            self._view.mute()
            return
        await self._view.bump(self._thread)  # type: ignore[arg-type]

    async def disable(self) -> None:
        if self._disabled:
            return
        self._disabled = True
        if self._is_muted is not None and self._is_muted():
            self._view.mute()  # disable locally, edit nothing
        await self._view.disable()


class DiscordSurface:
    """A Discord thread, driven through the frontend protocol.

    Args:
        thread: The thread (or channel, for inline-reply mode) to post in.
        status_message: The user's own message, for the emoji status
            reaction. Omit for flows that have no user message — scheduled
            runs and webhook triggers — and status becomes a no-op.
        model: Used only to widen the stall thresholds for slower models.
        interrupt_runner: The backend the Stop button interrupts. Without it,
            ``offer_interrupt`` still returns a working handle so callers need
            no special case; it simply has no button behind it.
        allowed_user_ids: Who may answer the prompts this surface posts.
            Omitted, it is discovered from the chat cog through the thread's
            client (see :func:`discover_allowed_user_ids`); ``None`` there too
            means anyone may answer.
    """

    frontend = "discord"

    def __init__(
        self,
        thread: discord.Thread | discord.TextChannel,
        *,
        status_message: discord.Message | None = None,
        status_manager: StatusManager | None = None,
        model: str | None = None,
        working_dir: str | None = None,
        interrupt_runner: object | None = None,
        interrupt_view: StopView | None = None,
        allowed_user_ids: Collection[int] | None = None,
    ) -> None:
        self._thread = thread
        self._status_message = status_message
        self._allowed_user_ids = (
            _as_allowlist(allowed_user_ids)
            if allowed_user_ids is not None
            else discover_allowed_user_ids(thread)
        )
        self._model = model
        self.working_dir = working_dir
        self._interrupt_runner = interrupt_runner
        self._interrupt_view = interrupt_view
        self._status: StatusManager | None = status_manager
        self._thread_missing = False
        self._muted = False
        self._stop_views: list[StopView] = [] if interrupt_view is None else [interrupt_view]

    # -- identity ----------------------------------------------------------
    @property
    def thread_key(self) -> ThreadKey:
        """Discord snowflakes are used verbatim — no surrogate needed."""
        return self._thread.id

    @property
    def external_id(self) -> str:
        return str(self._thread.id)

    @property
    def native_thread(self) -> discord.Thread | discord.TextChannel:
        """The Discord object behind this surface.

        An escape hatch for the flows that are still Discord-only — chiefly
        AskUserQuestion, whose views are persisted and restored across a bot
        restart. Everything expressible in the protocol should use the protocol;
        this exists so the remainder does not have to smuggle a raw thread
        alongside the surface.
        """
        return self._thread

    @property
    def capabilities(self) -> SurfaceCapabilities:
        return DISCORD_CAPABILITIES

    @property
    def allowed_user_ids(self) -> frozenset[int] | None:
        """Who may answer this surface's prompts; ``None`` means anyone."""
        return self._allowed_user_ids

    @property
    def thread(self) -> discord.Thread | discord.TextChannel:
        """The underlying thread, for code that is still Discord-specific."""
        return self._thread

    # -- output ------------------------------------------------------------
    async def send_text(self, text: str) -> str | None:
        if self.muted:
            return None
        last: discord.Message | None = None
        for chunk in render_for(text, DISCORD_CAPABILITIES):
            try:
                last = await self._thread.send(chunk)
            except discord.NotFound:
                self._remember_missing_thread()
                return None
            except discord.HTTPException:
                logger.warning("Failed to send message chunk", exc_info=True)
                return None
        return str(last.id) if last else None

    async def send_notice(self, notice: Notice) -> str | None:
        if self.muted:
            return None
        embed = discord.Embed(color=_NOTICE_COLOR.get(notice.level, COLOR_INFO))
        if notice.title:
            embed.title = notice.title[:256]
        if notice.body:
            body = f"```\n{notice.body}\n```" if notice.monospace_body else notice.body
            embed.description = body[:4096]
        for name, value in notice.fields:
            embed.add_field(name=name[:256], value=value[:1024], inline=True)
        if notice.footer:
            embed.set_footer(text=notice.footer[:2048])
        try:
            sent = await self._thread.send(embed=embed)
        except discord.NotFound:
            self._remember_missing_thread()
            return None
        except discord.HTTPException:
            logger.warning("Failed to send notice", exc_info=True)
            return None
        return str(sent.id)

    async def deliver_files(self, files: Sequence[OutboundFile]) -> None:
        if self.muted or not files:
            return
        paths = [f.path for f in files if f.path]
        blobs = [(f.display_name, f.blob) for f in files if f.blob is not None]
        if paths:
            await send_files(self._thread, paths, self.working_dir, require_delivery=True)  # type: ignore[arg-type]
        if blobs:
            await send_file_blobs(self._thread, blobs)  # type: ignore[arg-type]

    async def send_markdown_cards(self, text: str) -> None:
        """Show a Markdown document inline as Components V2 cards."""
        if self.muted:
            return
        from .discord_ui.md_cards import build_views

        for view in build_views(text):
            await self._thread.send(view=view, allowed_mentions=discord.AllowedMentions.none())

    def open_stream(self) -> DiscordStream:
        return DiscordStream(StreamingMessageManager(self._thread, is_muted=lambda: self.muted))

    async def open_activity(self, spec: ActivitySpec) -> DiscordActivity:
        if self.muted:
            return DiscordActivity(None, spec)
        message: discord.Message | None = None
        try:
            message = await self._thread.send(embed=_activity_embed(spec, spec.detail))
        except discord.NotFound:
            self._remember_missing_thread()
        except discord.HTTPException:
            pass
        return DiscordActivity(message, spec, is_muted=lambda: self.muted)

    @property
    def muted(self) -> bool:
        """Nothing more may reach this thread: it was archived, deleted or is gone."""
        return self._muted or self._thread_missing

    def mute(self) -> None:
        """Go silent at once: the thread was archived or deleted mid-turn.

        Discord un-archives a thread the moment anything is posted or edited in
        it, so a run still finishing after the person put the thread away would
        bring it straight back. The chat cog stops the run separately; from
        here on every send, edit, Stop-button bump, status reaction and stall
        notice is dropped with a debug log instead. Synchronous so a gateway
        handler can call it before awaiting anything, and idempotent.
        """
        if self._muted:
            return
        self._muted = True
        logger.debug("Thread %s muted; dropping further delivery", self._thread.id)
        for view in self._stop_views:
            view.mute()
        status = self._status
        if status is not None:
            # The stall notice and emoji changes run on the status manager's own
            # timers; cancelling them is what keeps the "no activity" line from
            # landing in the archived thread after the surface went quiet.
            status._cancel_stall_timer()  # pyright: ignore[reportPrivateUsage]
            debounce = status._debounce_task  # pyright: ignore[reportPrivateUsage]
            if debounce is not None and not debounce.done():
                debounce.cancel()

    def _remember_missing_thread(self) -> None:
        if not self._thread_missing:
            logger.info("Thread %d disappeared; disabling further delivery", self._thread.id)
        self._thread_missing = True

    # -- state -------------------------------------------------------------
    async def set_status(self, status: StatusKind) -> None:
        if self.muted:
            return
        manager = self._ensure_status()
        if manager is None:
            return
        if status is StatusKind.DONE:
            await manager.set_done()
        elif status is StatusKind.ERROR:
            await manager.set_error()
        elif status is StatusKind.COMPACTING:
            await manager.set_compact()
        elif status is StatusKind.HOOK:
            await manager.set_hook()
        elif status in _TOOL_STATUSES:
            await manager.set_tool(_TOOL_STATUSES[status])
        else:
            await manager.set_thinking()

    async def clear_status(self) -> None:
        if self._status is not None and not self.muted:
            await self._status.cleanup()

    def _ensure_status(self) -> StatusManager | None:
        if self._status is None and self._status_message is not None:
            self._status = StatusManager(self._status_message, model=self._model)
        return self._status

    # -- interaction -------------------------------------------------------
    async def prompt_choice(self, prompt: ChoicePrompt) -> tuple[str, ...] | None:
        if self.muted:
            # Nobody can answer in a closed thread: fall back as a timeout
            # would, so a permission request still fails closed.
            default = prompt.default_on_timeout
            return (default,) if default is not None else None
        view = ChoiceView(prompt, allowed_user_ids=self._allowed_user_ids)
        embed = discord.Embed(
            title=(prompt.header or "Question")[:256],
            description=prompt.question[:4096],
            color=COLOR_INFO,
        )
        try:
            await self._thread.send(content=_mention_text(prompt.notify), embed=embed, view=view)
        except discord.HTTPException:
            logger.warning("Failed to post choice prompt", exc_info=True)
            # The prompt never reached the user, so fall back the same way a
            # timeout would — a permission request must still fail closed.
            default = prompt.default_on_timeout
            return (default,) if default is not None else None
        return await view.wait_for_answer()

    async def prompt_form(self, prompt: FormPrompt) -> dict[str, str] | None:
        """Discord modals can only open from an interaction, so the form is
        offered behind a button rather than appearing unprompted."""
        if self.muted:
            return None
        view = FormLauncher(prompt, allowed_user_ids=self._allowed_user_ids)
        embed = discord.Embed(
            title=prompt.title[:256],
            description=(prompt.description or "")[:4096] or None,
            color=COLOR_INFO,
        )
        try:
            await self._thread.send(content=_mention_text(prompt.notify), embed=embed, view=view)
        except discord.HTTPException:
            logger.warning("Failed to post form prompt", exc_info=True)
            return None
        return await view.wait_for_answer()

    async def prompt_url(self, title: str, url: str, *, notify: Mention | None = None) -> bool:
        if self.muted:
            return False
        view = discord.ui.View(timeout=None)
        view.add_item(discord.ui.Button(label=title[:80], url=url))
        try:
            await self._thread.send(content=_mention_text(notify), view=view)
        except discord.HTTPException:
            logger.warning("Failed to post URL prompt", exc_info=True)
            return False
        return True

    async def offer_interrupt(self, on_stop: Callable[[], Awaitable[None]]) -> DiscordInterrupt:
        view = self._interrupt_view or StopView(_StopAdapter(on_stop))  # type: ignore[arg-type]
        if view not in self._stop_views:
            self._stop_views.append(view)
        if self.muted:
            view.mute()
        return DiscordInterrupt(view, self._thread, is_muted=lambda: self.muted)

    # -- management --------------------------------------------------------
    async def rename(self, title: str) -> None:
        if not isinstance(self._thread, discord.Thread):
            return  # a channel is not ours to rename
        if self.muted:
            return  # a rename would un-archive the thread
        with contextlib.suppress(discord.HTTPException):
            await self._thread.edit(name=title[:100])

    async def recent_transcript(self, days: int) -> str | None:
        from .discord_ui.thread_context import build_recent_transcript

        if not isinstance(self._thread, discord.Thread):
            return None
        return await build_recent_transcript(self._thread, days=days)


class _StopAdapter:
    """Lets StopView, which expects a backend, drive an arbitrary callback."""

    def __init__(self, on_stop: Callable[[], Awaitable[None]]) -> None:
        self._on_stop = on_stop

    async def interrupt(self) -> None:
        await self._on_stop()


class FormLauncher(discord.ui.View):
    """A button that opens the modal — Discord requires an interaction.

    Like :class:`ChoiceView`, the clock is ours rather than discord.py's, so a
    view that never gets dispatched cannot hang the session.
    """

    def __init__(
        self, prompt: FormPrompt, *, allowed_user_ids: frozenset[int] | None = None
    ) -> None:
        super().__init__(timeout=prompt.timeout_seconds)
        self._prompt = prompt
        self.allowed_user_ids = allowed_user_ids
        self._answer: asyncio.Future[dict[str, str] | None] = (
            asyncio.get_running_loop().create_future()
        )
        button = discord.ui.Button(
            label=prompt.submit_label[:80], style=discord.ButtonStyle.primary
        )
        button.callback = self._open  # type: ignore[method-assign]
        self.add_item(button)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await check_allowed(interaction, self.allowed_user_ids)

    async def _open(self, interaction: discord.Interaction) -> None:
        modal = FormModal(self._prompt, allowed_user_ids=self.allowed_user_ids)
        await interaction.response.send_modal(modal)
        answers = await modal.wait_for_answer(self._prompt.timeout_seconds)
        if not self._answer.done():
            self._answer.set_result(answers)
        self.stop()

    async def wait_for_answer(self) -> dict[str, str] | None:
        try:
            return await asyncio.wait_for(
                asyncio.shield(self._answer), self._prompt.timeout_seconds
            )
        except (TimeoutError, asyncio.CancelledError):
            return None


_TOOL_STATUSES: dict[StatusKind, ToolCategory] = {
    StatusKind.TOOL_READ: ToolCategory.READ,
    StatusKind.TOOL_EDIT: ToolCategory.EDIT,
    StatusKind.TOOL_COMMAND: ToolCategory.COMMAND,
    StatusKind.TOOL_WEB: ToolCategory.WEB,
    StatusKind.TOOL_OTHER: ToolCategory.OTHER,
}


def _activity_embed(spec: ActivitySpec, detail: str | None) -> discord.Embed:
    suffix = "..." if spec.kind == "tool" else ""
    embed = discord.Embed(title=f"{_activity_title(spec)}{suffix}"[:256], color=COLOR_TOOL)
    if detail:
        embed.description = detail[:4096]
    return embed


def _activity_title(spec: ActivitySpec) -> str:
    icon = CATEGORY_ICON.get(spec.category, _ACTIVITY_ICON) if spec.category else _ACTIVITY_ICON
    return f"{icon} {spec.title}"


def _prepare_stream_text(text: str) -> str:
    return wrap_tables_in_fences(
        text,
        max_width=DISCORD_CAPABILITIES.monospace_width,
        cjk_is_double_width=DISCORD_CAPABILITIES.monospace_cjk_is_double_width,
    )


def _mention_text(mention: Mention | None) -> str | None:
    return f"<@{mention.external_user_id}>" if mention else None
