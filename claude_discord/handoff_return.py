"""Return handoff worker results to the originating Discord conversation."""

from __future__ import annotations

import contextlib
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from claude_code_core.handoffs.protocol import (
    MAX_PAYLOAD_VALUE_CHARS,
    ConversationCoordinate,
    HandoffEvent,
    HandoffEventKind,
    HandoffProtocolError,
    HandoffTask,
    next_sequence,
)
from claude_code_core.handoffs.state import HandoffTrigger, Transition, apply

from .database.handoff_repo import HandoffRepository
from .handoff_discord import channel_in_guild
from .session_lifecycle import CloseAuthorization, CloseState, SessionLifecycleService
from .thread_policy import may_post_unsolicited, thread_is_archived

logger = logging.getLogger(__name__)

RESULT_SUMMARY_CHARS = MAX_PAYLOAD_VALUE_CHARS


async def record_and_deliver_handoff_result(
    *,
    repo: HandoffRepository,
    bot: Any,
    task_id: str,
    local_agent_id: str,
    text: str | None,
    error: str | None,
    now: datetime | None = None,
    event_id_factory: Any | None = None,
    on_transition: Callable[[HandoffTask, Transition], Awaitable[None]] | None = None,
) -> bool:
    """Record a worker result and try to send it back to the task origin.

    ``on_transition`` is told about the terminal transition (and handed the
    result event through ``Transition.note``) so the job thread can show it.
    """
    stamp = (now or datetime.now(UTC)).astimezone(UTC)
    recipient = local_agent_id.strip().lower()
    task = await repo.get_task(task_id, recipient)
    if task is None:
        raise ValueError(f"no stored handoff {task_id} for recipient {recipient}")

    outcome = "failed" if error else "completed"
    summary = _summary(text=text, error=error)
    last = await repo.last_sequence(task.task_id)
    try:
        sequence = next_sequence(last if last is not None else 0)
    except HandoffProtocolError as exc:
        # No result event can be minted, so the outbox gets nothing — but the
        # job must still reach a terminal state, or it sits at RUNNING with
        # nothing running. Fail it visibly and let the hook show that.
        logger.error("handoff %s: cannot record its result (%s); failing the job", task_id, exc)
        transition = await _finish_job(
            repo,
            task_id=task.task_id,
            recipient=recipient,
            outcome="failed",
            now=stamp,
            note=f"could not record the result: event sequence exhausted ({exc})",
        )
        if transition is not None and on_transition is not None:
            try:
                await on_transition(task, transition)
            except Exception:
                logger.warning("handoff status hook failed for %s", task_id, exc_info=True)
        return False
    event = HandoffEvent(
        event_id=_new_event_id(event_id_factory),
        kind=HandoffEventKind.RESULT,
        task_id=task.task_id,
        sender=task.recipient,
        recipient=task.sender,
        sequence=sequence,
        created_at=stamp,
        payload={"outcome": outcome, "summary": summary},
    )

    result_recorded = await repo.record_result(task.task_id, recipient, event=event, now=stamp)
    if result_recorded:
        transition = await _finish_job(
            repo,
            task_id=task.task_id,
            recipient=recipient,
            outcome=outcome,
            now=stamp,
        )
        if transition is not None and on_transition is not None:
            try:
                await on_transition(task, transition)
            except Exception:
                logger.warning("handoff status hook failed for %s", task_id, exc_info=True)

    return await deliver_pending_handoff_results(repo=repo, bot=bot, now=stamp)


async def deliver_pending_handoff_results(
    *,
    repo: HandoffRepository,
    bot: Any,
    now: datetime | None = None,
    limit: int = 20,
) -> bool:
    """Try due outbox deliveries. Returns True when at least one delivery succeeds."""
    stamp = (now or datetime.now(UTC)).astimezone(UTC)
    delivered_any = False
    for entry in await repo.pending_deliveries(now=stamp, limit=limit):
        try:
            target = await _resolve_destination(bot, entry.destination)
            origin_open = await may_post_unsolicited(target)
            if origin_open:
                await target.send(_render_result_message(entry.to_event()))
        except Exception as exc:
            logger.warning("Could not deliver handoff result %s", entry.event_id, exc_info=True)
            await repo.record_delivery_failure(entry.id, now=stamp, error=str(exc))
            continue
        if not origin_open:
            # The person put the origin conversation away; a post would bring
            # it back. The result waits in the outbox (bounded retries) in case
            # they reopen it, and the finished job's own thread still closes.
            logger.info("handoff result %s held: its origin is archived", entry.event_id)
            await repo.record_delivery_failure(
                entry.id, now=stamp, error="origin conversation is archived; not posted"
            )
        else:
            await repo.mark_delivered(entry.id, now=stamp)
            delivered_any = True
        await _close_worker_thread(
            repo,
            bot=bot,
            task_id=entry.task_id,
            recipient=entry.recipient,
        )
    return delivered_any


async def _finish_job(
    repo: HandoffRepository,
    *,
    task_id: str,
    recipient: str,
    outcome: str,
    now: datetime,
    note: str | None = None,
) -> Transition | None:
    job = await repo.get_job(task_id, recipient)
    if job is None:
        return None
    trigger = HandoffTrigger.FAIL if outcome == "failed" else HandoffTrigger.COMPLETE
    await repo.finish_attempt(
        task_id, recipient, attempt=job.attempt, outcome=outcome, detail=note, now=now
    )
    transition = apply(job, trigger, now=now, note=note or outcome)
    if not await repo.save_transition(transition):
        return None
    return transition


async def _resolve_destination(bot: Any, destination: ConversationCoordinate) -> Any:
    target_id = destination.thread_id or destination.channel_id
    target = bot.get_channel(target_id)
    if target is None:
        target = await bot.fetch_channel(target_id)
    if not hasattr(target, "send"):
        raise ValueError(f"handoff destination {target_id} cannot receive messages")
    # The coordinate came from the peer; the guild on the resolved channel is
    # Discord's. They must agree, or the "origin" is somewhere the peer chose.
    if not channel_in_guild(target, destination.guild_id):
        logger.warning(
            "refusing handoff delivery to %s: not in reply guild %s",
            target_id,
            destination.guild_id,
        )
        raise ValueError(f"handoff destination {target_id} is not in guild {destination.guild_id}")
    return target


async def _close_worker_thread(
    repo: HandoffRepository,
    *,
    bot: Any,
    task_id: str,
    recipient: str,
) -> None:
    """Close the finished job's session so its row and its thread agree.

    A bare archive left the row open — a ghost that kept a spoken tag and
    counted as a live session. The lifecycle service closes the row on the
    workflow's authority and archives the thread (without locking it, so the
    job's history can still be read). Only a thread with no session row falls
    back to the plain archive, and never one that is already out of sight.
    """
    thread_id = await repo.get_job_thread(task_id, recipient)
    if thread_id is None:
        return

    lifecycle = _lifecycle(bot)
    if lifecycle is not None:
        try:
            outcome = await lifecycle.close(
                thread_id, CloseAuthorization.from_workflow("handoff", close_on_done=True)
            )
        except Exception:
            logger.warning("Could not close handoff worker session %s", thread_id, exc_info=True)
            return
        if outcome.state is not CloseState.NO_SESSION:
            return

    thread = bot.get_channel(thread_id)
    if thread is None:
        with contextlib.suppress(Exception):
            thread = await bot.fetch_channel(thread_id)
    if thread is None or not hasattr(thread, "edit") or thread_is_archived(thread):
        return

    try:
        await thread.edit(archived=True, reason="handoff completed")
    except Exception:
        logger.warning("Could not archive handoff worker thread %s", thread_id, exc_info=True)


def _lifecycle(bot: Any) -> SessionLifecycleService | None:
    """The chat cog's lifecycle service, when this bot runs one."""
    cogs = getattr(bot, "cogs", None)
    # discord.py hands out a read-only mapping proxy, not a dict.
    chat = cogs.get("ClaudeChatCog") if isinstance(cogs, Mapping) else None
    lifecycle = getattr(chat, "lifecycle", None)
    return lifecycle if isinstance(lifecycle, SessionLifecycleService) else None


def _render_result_message(event: HandoffEvent) -> str:
    summary = str(event.payload.get("summary") or "").strip()
    outcome = str(event.payload.get("outcome") or "completed")
    prefix = "✅ HomePC result" if outcome == "completed" else "⚠️ HomePC handoff failed"
    return f"{prefix}\n\n{summary}"


def _summary(*, text: str | None, error: str | None) -> str:
    raw = error if error else text
    cleaned = " ".join((raw or "").split())
    if not cleaned:
        cleaned = "The worker finished without a text result."
    return cleaned[:RESULT_SUMMARY_CHARS]


def _new_event_id(event_id_factory: Any | None) -> str:
    if event_id_factory is not None:
        return str(event_id_factory())
    return str(uuid.uuid4())


__all__ = [
    "RESULT_SUMMARY_CHARS",
    "deliver_pending_handoff_results",
    "record_and_deliver_handoff_result",
]
