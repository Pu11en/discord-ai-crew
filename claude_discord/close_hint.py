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
When the person asks you to close, end, or wrap up this session, do it yourself \
as your last action — do not tell them to run a command:
```bash
curl -s -X POST "$CCDB_API_URL/api/threads/{thread_id}/close" \\
  -H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json" \\
  --data @- <<'JSON'
{{"actor": "{actor_id}", "wrap_up": "<2-4 plain lines: what is done, what is left, next step>"}}
JSON
```
It answers `pending` mid-turn and finishes when the turn ends: your wrap-up is \
kept and the thread archived. Nothing is deleted; it stays resumable. Only when \
they ask — the endpoint refuses a close without their authority.

To close another session they name ("close the X session"): `GET \
$CCDB_API_URL/api/sessions?limit=100` (same Authorization header), match X \
against each `thread_name`, `voice_label` (spoken tag) and \
`working_dir` (folder); if two match and \
it is unclear, say which and ask. Close each with `POST \
$CCDB_API_URL/api/threads/<id>/close` and `{{"actor": "{actor_id}", "wrap_up": \
"closed from thread {thread_id} at their request"}}`, then say in one line what \
closed. Finished-looking sessions you notice: offer to close them in one line; \
never close one unasked."""


def build_close_hint(*, thread_id: int, actor_id: int | str) -> str:
    """The per-turn hint naming this thread's close endpoint and its authority."""
    return _TEMPLATE.format(thread_id=int(thread_id), actor_id=actor_id)
