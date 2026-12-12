"""How a session ends itself when the person in the thread says to.

"Close this session" is said to the agent, in the thread — but closing was a
slash command only, so the agent had to answer "I can't" and the person had to
do it by hand. The capability is `POST /api/threads/{id}/close`, which records
the close as :class:`CloseAuthority.USER_INSTRUCTION` and carries the actor who
asked; this module is the other half, the one sentence that tells the session
the endpoint exists. A capability nothing mentions is a capability nobody uses.

The hint is deliberately tiny and injected per turn, and it states the one
condition that matters: the person has to have asked. The endpoint enforces the
same thing — it refuses a close with no actor — so the hint cannot be talked
into a close the service would not accept.

The second paragraph covers "close the <name> session" said in one thread about
another: find it via ``GET /api/sessions`` (name, spoken tag or folder) and
close it with the same actor. It lived only in a personal rulebook before, so
instances without that rulebook could not do it (harness inbox, 1 Dec 2026).
"""

from __future__ import annotations

_TEMPLATE = """\
## Closing this session
Close it yourself as your last action — never tell them to run a command — when \
the person asks you to close, end, or wrap up, or when this chat was for one job \
(a question, one fix, a gift) and it is done: first hand what it learned to the \
project's planning (Deck cards, its plan file, or the session that started it), \
then send your done message and close. If they may still reply, leave it open.
```bash
curl -s -X POST "$CCDB_API_URL/api/threads/{thread_id}/close" \\
  -H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json" \\
  --data @- <<'JSON'
{{"actor": "{actor_id}", "wrap_up": "<2-4 plain lines: what is done, what is left, next step>"}}
JSON
```
It answers `pending` mid-turn and finishes when the turn ends: your wrap-up is \
kept and the thread archived. Nothing is deleted; it stays resumable. The actor \
above carries their authority; the endpoint refuses a close without it.

To close another session they name ("close the X session"): `GET \
$CCDB_API_URL/api/sessions?limit=100` (same Authorization header), match X \
against each `thread_name`, `voice_label` (spoken tag) and \
`working_dir` (folder); if two match and \
it is unclear, say which and ask. Close each with `POST \
$CCDB_API_URL/api/threads/<id>/close` and `{{"actor": "{actor_id}", "wrap_up": \
"closed from thread {thread_id} at their request"}}`, then say in one line what \
closed. Other finished-looking sessions you notice: offer to close them in one line.

## Replies
No "on it" or "still working" posts: speak when something is ready, stuck, or a \
big job passes 30 minutes. Use plain words; file:line and ids go only in notes."""


def build_close_hint(*, thread_id: int, actor_id: int | str) -> str:
    """The per-turn hint naming this thread's close endpoint and its authority."""
    return _TEMPLATE.format(thread_id=int(thread_id), actor_id=actor_id)
