"""The short, exact briefs Ultrabuild hands its sessions.

Each part session gets only what it needs: its goal, its cards, its works-when
list, where it sits in the build order, the project's rules and how to report.
The checker never sees the part's chat, only the result and the works-when
list. Wording follows the ultrabuild skill (``~/.agents/skills/ultrabuild``).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ultrabuild import Build, Part

_AUTH = '-H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json"'


def _bullets(lines: list[str], empty: str = "(none)") -> str:
    return "\n".join(f"- {line}" for line in lines) if lines else f"- {empty}"


def _order(build: Build, part: Part) -> str:
    rows = []
    for p in build.parts:
        mark = "  <- this part" if p.name == part.name else ""
        wait = f" (after {', '.join(p.after)})" if p.after else ""
        rows.append(f"- {p.name}: {p.goal}{wait}{mark}")
    return "\n".join(rows)


def _answer(part: Part) -> str:
    return f"The owner's answer when this part stopped: {part.answer}\n" if part.answer else ""


def _report(url: str, body: str) -> str:
    return f"curl -s -X POST \"{url}\" {_AUTH} \\\n  -d '{body}'"


def _lessons(lessons: list[str] | None) -> str:
    if not lessons:
        return ""
    head = "Lessons from earlier builds (follow them unless your goal says otherwise):"
    return f"{head}\n{_bullets(lessons)}\n"


def _reuse(part: Part) -> str:
    if any(card.lower().startswith("reuse first") for card in part.cards):
        return (
            "Reuse what the 'Reuse first' card names, as it is; hand-writing what it already "
            "does is a finding.\n"
        )
    return (
        "No card names code to reuse, so do code research first (the build-researcher skill): "
        "find proven libraries or repos that already do this, check each is real, maintained and "
        "licensed for this use, reuse the best as it is and name it in your progress file.\n"
    )


_IMPOSSIBLE = (
    "If a works-when line cannot be met as written (it promises something impossible), stop and "
    'report surprise with a summary starting "Impossible:" and the reason; never fake a pass.\n'
)


def screenshot_path(build: Build, part: Part) -> str:
    """Where a part saves the screenshot of its try-it version (outside the repo)."""
    return os.path.join(os.path.dirname(build.merge_worktree), "screens", f"{part.name}.png")


def _try_first(build: Build, part: Part) -> str:
    if not part.try_first:
        return ""
    return f"""Try-it first: this part makes something the owner looks at.
Build a small try-it version first (the smallest piece he could look at), check it looks
right, and save a screenshot of it as
{screenshot_path(build, part)} (outside the repo; do not commit it). Then build the rest.
Add "screenshot" with that path to your built report; leave it out if no picture could be made.

"""


def builder_prompt(build: Build, part: Part, url: str, *, lessons: list[str] | None = None) -> str:
    """The brief of one part's builder session (with the builder's lessons, when on)."""
    shot = '"screenshot": "' + screenshot_path(build, part) + '", ' if part.try_first else ""
    before = _try_first(build, part) + _answer(part) + _lessons(lessons)
    built = _report(
        url,
        '{"part": "' + part.name + '", "kind": "built", "thread_id": "\'$DISCORD_THREAD_ID\'", '
        '"token": "' + part.token + '", ' + shot + '"proof": "<commit sha + check command and '
        'its output>"}',
    )
    surprise = _report(
        url,
        '{"part": "' + part.name + '", "kind": "surprise", "thread_id": '
        '"\'$DISCORD_THREAD_ID\'", "token": "' + part.token + '", '
        '"summary": "<what came up, plain words>", '
        '"cards": ["<question for the owner, with lettered choices A/B/C and your pick>"]}',
    )
    return f"""[ULTRABUILD PART — use the ultrabuild skill, "Part" section]
Build: {build.title} (build {build.id}). You build one part: {part.name}.
Goal: {part.goal}

Its decisions (Deck cards):
{_bullets(part.cards)}

Works when (a separate checker tests exactly these before your part counts):
{_bullets(part.works_when)}

Build order (other parts run at the same time in their own worktrees; stay inside yours):
{_order(build, part)}

{before}Where: worktree {part.worktree}, branch {part.branch}.
Project rules: AGENTS.md / CLAUDE.md here.
{build.rules}
{_reuse(part)}{_IMPOSSIBLE}Rules: tests first, smallest change, commit on this branch.
No push, PR, deploy, restart, paid tools or messages to people. Never ask the owner anything and
never open helpers.
When it works: commit, run the project's checks, then report built:
{built}
A surprise (needs the owner's decision, outside the plan, money, publishing, a client's live system):
stop this part only and report it with the questions for the owner:
{surprise}
Then end your turn; the bot closes this session when the checker passes."""


def checker_prompt(build: Build, part: Part, url: str, *, lessons: list[str] | None = None) -> str:
    """The brief of a fresh checker: it never saw the part's chat (sees the builder lessons)."""
    taught = (
        f"Lessons the builder was given (a break of one is a finding):\n{_bullets(lessons)}\n"
        if lessons
        else ""
    )
    verdict = _report(
        url,
        '{"part": "' + part.name + '", "kind": "check", "thread_id": "\'$DISCORD_THREAD_ID\'", '
        '"token": "'
        + part.check_token
        + '", "verdict": "pass or fail", "findings": "<what fails, plain words>", '
        '"proof": "<commands run and their output>"}',
    )
    return f"""[ULTRABUILD CHECK — use the ultrabuild skill, "Check" section]
You are the separate checker for part {part.name} of the build {build.title}.
You did not build it. Check the result only, not anyone's reasoning.
Goal of the part: {part.goal}

Works when (check every line; each needs evidence you saw yourself):
{_bullets(part.works_when)}

Where: worktree {part.worktree}, branch {part.branch}, checked commit {part.checked_sha[:12]}
(compare with {build.base[:12]}). Check that commit; later commits are not merged.
Read the diff, run the project's tests and checks, and try to break each works-when line.
Do not fix or commit anything. A missing test, a skipped line or a claim without evidence is a fail.
Build rules (obey any CHECKER SCOPE; only normal-use breaks fail, rare crash timing is a note):
{build.rules}
{taught}Builder's note: {part.proof or "(none)"}
Report once, then end your turn:
{verdict}"""


def fix_prompt(build: Build, part: Part) -> str:
    """The checker's findings, sent back to the same part session."""
    return f"""[ULTRABUILD — check {part.rounds} of part {part.name} ({build.title}) failed]
The separate checker found:
{part.note}
Fix exactly that (tests first), commit, rerun the checks, then report built again with the
same command as before. A fresh checker looks again; too many failed checks stop this part."""


def merge_prompt(build: Build, part: Part, url: str) -> str:
    """Brief for the session that merges a part whose merge had conflicts."""
    merged = _report(
        url,
        '{"part": "' + part.name + '", "kind": "merged", "thread_id": "\'$DISCORD_THREAD_ID\'", '
        '"token": "'
        + part.merge_token
        + '", "ok": true, "proof": "<merge commit sha + check command and its output>"}',
    )
    return f"""[ULTRABUILD MERGE — use the ultrabuild skill, "Merge" section]
Build: {build.title}. Merge part {part.name} (branch {part.branch}) into the build branch
{build.branch}, checked out here ({build.merge_worktree}). A plain merge stopped on conflicts:
{part.note or "(no detail)"}
{_answer(part)}Run: git merge --no-ff {part.checked_sha or part.branch} (the checked commit).
Solve each conflict so both sides keep working (read both parts' goals below),
run the project's checks, commit the merge. Never drop a side.
Parts:
{_order(build, part)}
When done, report:
{merged}
If it cannot be merged without a decision from the owner, report "kind": "surprise" with
"summary" and "cards" to the same address instead. No push, PR or deploy."""


def resume_part_prompt(build: Build, part: Part, note: str) -> str:
    return f"""[ULTRABUILD — part {part.name} of {build.title} goes on]
The note from the planning chat (The owner's answers, or what to do differently):
{note or "(no note given)"}
Carry on from where you stopped, with the same rules, and report built when it works."""


def stopped_prompt(build: Build, part: Part, *, strike: str = "") -> str:
    """Wakes the planning session: one part stopped.

    Outside plan mode nothing goes on the Deck (The owner, 5 Dec): a stop with no real choice
    is fixed and resumed at once without a message; a real choice is asked in the chat,
    marked urgent.
    """
    blocked = [p.name for p in build.parts if p.blocked_by == part.name]
    scope = (
        f"The parts that need it stopped too ({', '.join(blocked)}) and go on when it does; "
        "the other parts keep building."
        if blocked
        else "Only this part stopped; the other parts keep building."
    )
    resume = f"""curl -s -X POST "$CCDB_API_URL/api/builds/{build.id}/resume" {_AUTH} \\
  -d '{{"part": "{part.name}", "note": "<what to do differently, or their answers>"}}'"""
    if strike == "redesign":
        todo = f"""It failed its check twice. Stop patching: step back and redesign it, per the
ultrabuild skill's step-back steps:
1. Look for existing code to reuse: a proven library or repo that already does this job,
   reused as-is (build-researcher).
2. A fresh design review by the second AI (Astra), which also asks whether a works-when line
   promises the impossible.
3. Shrink or split the part at a clean boundary; simplest thing that meets their need.
Save the design as a file in the project, then resume the part with a note pointing at it.
The resume starts a fresh builder session in the same worktree:
{resume}
Send the owner no message about this; log it in the plan file."""
    elif strike == "ask":
        todo = f"""It failed its check {part.failed_checks} times, twice since its new design.
Do not design it a third time. Ask the owner right here in this chat, marked urgent (never a Deck card),
in plain words, what to do with this part, lettered choices, your pick marked (for example:
A drop it from this build, B keep the parts that work and leave it for later, C one more
try with their own idea). When he answers, resume the part:
{resume}"""
    elif part.surprise_cards:
        todo = f"""It needs the owner's choice. Ask them right here in this chat, marked urgent (never a
Deck card: builds are not plan mode), in their words, lettered choices, your pick marked:
{_bullets(part.surprise_cards)}
When he answers, resume the part:
{resume}"""
    else:
        todo = f"""Nothing waits on the owner. Fix the cause yourself and resume the part now, the
proper way (after two stops on one part: step back and simplify it, per the ultrabuild skill):
{resume}
Send the owner no message about this stop; log it in the plan file. Only a real choice that
only he can make is asked, right here in this chat, marked urgent (never a Deck card)."""
    return f"""[ULTRABUILD — build {build.title} ({build.id}): part {part.name} stopped]
Reason: {part.note}
{scope}
{todo}"""


def held_up_prompt(build: Build, slow: list[str], merged: list[str]) -> str:
    """Wakes the planning session once: one part holds the build up (q483 D)."""
    return f"""[ULTRABUILD — build {build.title} ({build.id}): held up by {", ".join(slow)}]
{", ".join(slow)} has been building for over two hours while these parts already passed
and merged into the build branch {build.branch}: {", ".join(merged)}.
Per the ultrabuild skill's held-up step, merge the finished parts into the main branch now:
1. Run the project's full checks (make verify) on the build branch first.
2. If they pass, merge the build branch into the main branch locally, with a commit.
   No push, no restart: they go live at the next batched restart.
3. Tell the owner one line in plain words, for example: "The finished parts of {build.title}
   are in the main code now; they go live at the next restart."
The build keeps going; {", ".join(slow)} merges later as usual. If the checks fail, fix it
the proper way or leave main untouched, and log it in the plan file."""


def paused_prompt(build: Build) -> str:
    return f"""[ULTRABUILD — build {build.title} ({build.id}) paused at its usage budget]
It used {build.runs_used} of {build.budget_runs} runs. Ask the owner right here in this chat,
marked urgent (never a Deck card): "Build {build.title} reached its usage limit: how should
it go on?" with choices like A raise the limit by about half, B no limit for this build,
C stop here and keep what is built (your pick marked).
On their answer, resume with:
curl -s -X POST "$CCDB_API_URL/api/builds/{build.id}/resume" {_AUTH} \\
  -d '{{"budget_runs": <new limit or null>}}'"""


def _lessons_ask(build: Build, cmd: str) -> str:
    if not cmd:
        return ""
    return (
        "\nAlso write 1-3 short lessons this build taught (what to do differently next time, "
        "plain words, one line each), one command per lesson:\n"
        f'{cmd} add --build {build.id} "<lesson>"'
    )


def _checklist_ask(build: Build, cmd: str) -> str:
    if not cmd:
        return ""
    seen = []
    if any(e.endswith("whole try failed") for e in build.events):
        seen.append("- the whole-thing try failed after the part checks passed")
    hints = "Seen in this build:\n" + "\n".join(seen) + "\n" if seen else ""
    return (
        "\nCompare what each checker passed with anything that failed later (the whole-thing "
        "try, a fix after merge, the owner's own use) and add one checklist line for each real "
        "checker miss, as a check the next checker runs (none if there was no miss):\n"
        f"{hints}"
        f'{cmd} add --build {build.id} "Checklist: <what to check>"'
    )


def finished_prompt(build: Build, *, lessons_cmd: str = "", numbers: str = "") -> str:
    if build.go_live == "plan":
        nxt = (
            "Next: run the project's full checks on that branch, merge it into the project's main "
            "branch with a commit, and put it live only as the approved plan says."
        )
    else:
        nxt = (
            "Next: run the project's full checks on that branch. Leave it on the build branch: "
            "merging into main or putting it live needs the owner's own yes, so ask them in this "
            "chat, marked urgent (A merge and put live, B merge only, C leave it on the branch; "
            "your pick marked), "
            "never a Deck card."
        )
    proofs = "\n".join(f"- {p.name}: {p.proof or 'checked'}" for p in build.parts)
    whole = (
        f"A whole-thing try on the merged build branch passed: {build.final_proof}\n"
        if build.final == "passed"
        else ""
    )
    shots = [p for p in build.parts if p.screenshot]
    pictures = (
        "Screenshots of the try-it versions: attach each to your message to the owner (add its path "
        "to your attachments file):\n"
        + "\n".join(f"- {p.name}: {p.screenshot}" for p in shots)
        + "\n"
        if shots
        else ""
    )
    return f"""[ULTRABUILD — build {build.title} ({build.id}) finished]
All {len(build.parts)} parts were built, checked by a separate checker and merged on branch
{build.branch} (worktree {build.merge_worktree}, from {build.base[:12]}).
Proof per part:
{proofs}
{whole}{pictures}{numbers}\
{nxt}{_lessons_ask(build, lessons_cmd)}{_checklist_ask(build, lessons_cmd)}
Then tell the owner in one short message: what was built, the proof, what is left, how to undo."""


def final_prompt(build: Build, url: str) -> str:
    """Brief of the checker that tries the whole merged build once before it counts."""
    verdict = _report(
        url,
        '{"kind": "final", "thread_id": "\'$DISCORD_THREAD_ID\'", "token": "'
        + build.final_token
        + '", "verdict": "pass or fail", "findings": "<what fails, plain words>", '
        '"proof": "<commands run and their output>"}',
    )
    lines = "\n".join(
        f"- {p.name}: {p.goal}\n" + "\n".join(f"  - {w}" for w in p.works_when) for p in build.parts
    )
    return f"""[ULTRABUILD CHECK — whole-thing try, use the ultrabuild skill, "Check" section]
Build: {build.title} ({build.id}). Every part was built, checked on its own and merged.
You did not build it. Before the build counts as finished, try the whole thing once,
all parts together, on the merged build branch {build.branch} (checked out here:
{build.merge_worktree}, compare with {build.base[:12]}).
Run the project's full checks. Then try each part's works-when lines on the merged result
and use it the way the owner would, end to end, looking for parts that break each other.
Parts and their works-when lines:
{lines}
Do not fix or commit anything. A line with no evidence you saw yourself is a fail.
Report once, then end your turn:
{verdict}"""


def final_nudge_prompt(build: Build, url: str) -> str:
    return f"""[ULTRABUILD — whole-thing try of {build.title}: no report yet]
This build waits for your verdict ("kind": "final") and has heard nothing for a long time.
Report now with the command from your brief ({url}): "pass" with proof, or "fail" with
findings. Without a report the build stops for the owner."""


def final_failed_prompt(build: Build) -> str:
    """Wakes the planning session: the merged build failed its whole-thing try."""
    return f"""[ULTRABUILD — build {build.title} ({build.id}): the whole-thing try failed]
All parts are merged on {build.branch} ({build.merge_worktree}), but trying everything
together failed:
{build.final_note or "(no findings)"}
Fix it on the build branch (tests first, the project's checks must pass, commit there), or,
if it needs the owner's decision, ask them right here in this chat, marked urgent (never a Deck card),
in their words with lettered choices and your pick. Then run the whole-thing try again:
curl -s -X POST "$CCDB_API_URL/api/builds/{build.id}/resume" {_AUTH} \\
  -d '{{"note": "<what was fixed>"}}'
Tell the owner in one short line what failed and what happens next."""


def nudge_prompt(build: Build, part: Part, kind: str, url: str) -> str:
    """One reminder to a session that went quiet without reporting."""
    return f"""[ULTRABUILD — part {part.name} of {build.title}: no report yet]
This build is waiting for your report ("kind": "{kind}") and has heard nothing for a long time.
If your work is done, report now with the command from your brief ({url}). If you are stuck,
report "kind": "surprise" with a summary and cards (builder or merge session) or "verdict": "fail"
with findings (checker). Without a report this part stops for the owner."""
