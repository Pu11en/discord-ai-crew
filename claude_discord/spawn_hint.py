"""How a session starts another session when the person in the thread says to.

Zed sessions can open a sibling chat with one launcher command; Discord
sessions could not, although the capability already existed as
``POST /api/spawn``. Nothing told the session about it, so the agent answered
"I can't" and the person had to open a thread by hand. This module is the
one-paragraph hint that names the endpoint, pre-filled with this thread as the
parent, the person to add to the new thread, and this session's folder.

Like the close hint, it states the one condition that matters: the person has
to have asked. A new session is a helper of this one (session families): it is
titled ``helper for <tag>:`` and closes itself with a one-line result when done.
"""

from __future__ import annotations

import json

_TEMPLATE = """\
## Starting another session
When the person asks you to start, open or spin up another session, create a new \
Discord thread yourself — do not tell them to do it:
```bash
curl -s -X POST "$CCDB_API_URL/api/spawn" \\
  -H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json" \\
  -d '{{"prompt": "<brief task, no secrets>", "thread_name": "<the job in plain words>", \\
       "working_dir": {working_dir}, "user_id": "{actor_id}", \\
       "parent_thread_id": "{thread_id}"}}'
```
Default to this project's folder (a catalog `path` for another). Add \
`"backend": "codex"` only if they name another agent. With no task, send \
`"empty": true, "auto_start": false`, a thread_name and no prompt. For a sub-job \
of this session (usual) add `"role": "helper", "goal": "…", "done_when": "…"`: \
it closes itself when done with proof, posts its result here (max 5). Give it \
only work the person isn't waiting on; keep talking here. Omit `role` \
for separate, long-lived work. Reply with the id. Only when they ask."""


def build_spawn_hint(*, thread_id: int, actor_id: int | str, working_dir: str) -> str:
    """The per-turn hint naming the spawn endpoint, pre-filled for this thread."""
    return _TEMPLATE.format(
        thread_id=int(thread_id),
        actor_id=int(actor_id),
        working_dir=json.dumps(str(working_dir)),
    )
