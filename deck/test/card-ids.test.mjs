// Card numbers the Deck hands out itself: a patch question with id "next" gets the next free
// number across every tab, under the same .card-ids.lock flock the bot uses (deck_cards.py).
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn, spawnSync, execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const SERVER = join(here, "..", "server.mjs");
const tmp = (p) => mkdtempSync(join(tmpdir(), p));

function deckHome() {
  const home = tmp("grill-ids-");
  const env = { ...process.env, GRILL_HOME: home };
  const tab = (topic) => JSON.parse(execFileSync(process.execPath, [SERVER, "new", "--topic", topic], { cwd: tmp("grill-ids-tab-"), env, encoding: "utf8" })).session;
  return { home, env, tab };
}
const card = (id, title, extra = {}) => ({ id, round: 1, title, options: [{ k: "A", text: "Yes" }, { k: "B", text: "No" }], rec: { option: "A", why: "w" }, ...extra });
const stateOf = (s) => JSON.parse(readFileSync(join(s, "state.json"), "utf8"));
const allIds = (...sessions) => sessions.flatMap((s) => stateOf(s).questions.map((q) => q.id));
function patchSync(env, session, body) {
  const r = spawnSync(process.execPath, [SERVER, "patch", "--session", session], { env, input: JSON.stringify(body), encoding: "utf8" });
  return { code: r.status, out: r.stdout, err: r.stderr };
}
// Runs a child to its end; resolves with its exit code and output.
function runAsync(cmd, args, env, input) {
  return new Promise((resolve) => {
    const c = spawn(cmd, args, { env, stdio: ["pipe", "pipe", "pipe"] });
    let out = "", err = "";
    c.stdout.on("data", (d) => { out += d; });
    c.stderr.on("data", (d) => { err += d; });
    c.on("close", (code) => resolve({ code, out, err }));
    c.stdin.end(input ?? "");
  });
}
const patchAsync = (env, session, body) => runAsync(process.execPath, [SERVER, "patch", "--session", session], env, JSON.stringify(body));

// The bot's allocation, as deck_cards.py add_cards does it: hold .card-ids.lock, take
// max(top on any tab, .card-ids.json top) + 1, save the counter, then call `patch` with the
// explicit id while still holding the lock.
const BOT = String.raw`
import fcntl, json, os, re, subprocess, sys, time
from pathlib import Path
home, session, server, title = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
with open(home / ".card-ids.lock", "a+") as h:
    fcntl.flock(h, fcntl.LOCK_EX)
    top = 0
    for st in (home / "sessions").glob("*/*/state.json"):
        try: qs = json.loads(st.read_text()).get("questions") or []
        except ValueError: continue
        for q in qs:
            m = re.fullmatch(r"q(\d+)", str(q.get("id")))
            if m: top = max(top, int(m.group(1)))
    try: kept = json.loads((home / ".card-ids.json").read_text()).get("top", 0)
    except (OSError, ValueError): kept = 0
    n = max(top, kept) + 1
    tmp = home / f".card-ids.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps({"top": n}))
    os.replace(tmp, home / ".card-ids.json")
    time.sleep(0.05)
    patch = {"questions": [{"id": f"q{n}", "round": 1, "title": title, "rec": {"option": "A", "why": "w"}}]}
    done = subprocess.run([sys.argv[5], server, "patch", "--session", session], input=json.dumps(patch), text=True, capture_output=True, timeout=60)
    if done.returncode: sys.exit(done.stderr)
    fcntl.flock(h, fcntl.LOCK_UN)
print(f"q{n}")
`;

test("next: one card gets the number after the highest on ANY tab; the CLI prints the numbers it gave", () => {
  const { env, tab, home } = deckHome();
  const a = tab("A"), b = tab("B");
  assert.equal(patchSync(env, a, { questions: [card("q40", "Old on A")] }).code, 0);
  const r = patchSync(env, b, { questions: [card("next", "First on B"), card("next", "Second on B")] });
  assert.equal(r.code, 0, r.err);
  const line = JSON.parse(r.out);
  assert.deepEqual(line.ids, ["q41", "q42"]);
  assert.deepEqual(stateOf(b).questions.map((q) => [q.id, q.title]), [["q41", "First on B"], ["q42", "Second on B"]]);
  assert.deepEqual(JSON.parse(readFileSync(join(home, ".card-ids.json"), "utf8")), { top: 42 }, "the shared counter moves on too");
  assert.ok(existsSync(join(home, ".card-ids.lock")), "the persistent lock file stays");
  // A number reserved by the bot but not written yet is never handed out again.
  writeFileSync(join(home, ".card-ids.json"), JSON.stringify({ top: 50 }));
  assert.deepEqual(JSON.parse(patchSync(env, a, { questions: [card("next", "After reserve")] }).out).ids, ["q51"]);
  // No "next" in the patch: the summary line stays as before (no ids key).
  assert.equal("ids" in JSON.parse(patchSync(env, a, { agent: { status: "waiting" } }).out), false);
});

test("next: 10 patches started at once across two tabs end with 10 distinct numbers and no lost card", async () => {
  const { env, tab } = deckHome();
  const a = tab("A"), b = tab("B");
  const results = await Promise.all(Array.from({ length: 10 }, (_, i) =>
    patchAsync(env, i % 2 ? b : a, { questions: [card("next", `Card ${i}`)] })));
  for (const r of results) assert.equal(r.code, 0, r.err);
  const printed = results.flatMap((r) => JSON.parse(r.out).ids);
  const ids = allIds(a, b);
  assert.equal(ids.length, 10, "no lost card");
  assert.equal(new Set(ids).size, 10, `distinct: ${ids}`);
  assert.deepEqual([...printed].sort(), [...ids].sort(), "printed numbers are the saved ones");
  const titles = [a, b].flatMap((s) => stateOf(s).questions.map((q) => q.title)).sort();
  assert.deepEqual(titles, Array.from({ length: 10 }, (_, i) => `Card ${i}`).sort());
});

test("next: five bot allocations mixed with five next patches across two tabs give ten distinct ids, no loss, no deadlock", async () => {
  const { env, tab, home } = deckHome();
  const a = tab("A"), b = tab("B");
  const jobs = Array.from({ length: 10 }, (_, i) => {
    const s = i % 2 ? b : a;
    return i % 2 === 0
      ? runAsync("python3", ["-c", BOT, home, s, SERVER, `Bot ${i}`, process.execPath], env)
      : patchAsync(env, s, { questions: [card("next", `Patch ${i}`)] });
  });
  const timer = new Promise((_, rej) => setTimeout(() => rej(new Error("deadlock: not done in 60 s")), 60_000).unref());
  const results = await Promise.race([Promise.all(jobs), timer]);
  for (const r of results) assert.equal(r.code, 0, r.err);
  const ids = allIds(a, b);
  assert.equal(ids.length, 10, `no lost card: ${ids}`);
  assert.equal(new Set(ids).size, 10, `distinct: ${ids}`);
});

test("an explicit id that exists with another title is refused as a new card; answering by id still works", () => {
  const { env, tab } = deckHome();
  const a = tab("A");
  assert.equal(patchSync(env, a, { questions: [card("q7", "Which color for the button?")] }).code, 0);
  const before = readFileSync(join(a, "state.json"), "utf8");
  const r = patchSync(env, a, { questions: [card("q7", "Should the bot text you at night?")] });
  assert.notEqual(r.code, 0);
  assert.match(r.err, /^grill: [^\n]+\n$/);
  assert.match(r.err, /q7 already exists with another title/);
  assert.match(r.err, /"next"/, "tells the writer how to get a free number");
  assert.equal(readFileSync(join(a, "state.json"), "utf8"), before, "the old card is untouched");

  const ok = patchSync(env, a, { questions: [{ id: "q7", status: "answered", answer: { kind: "option", option: "B" } }] });
  assert.equal(ok.code, 0, ok.err);
  const q = stateOf(a).questions[0];
  assert.equal(q.status, "answered");
  assert.equal(q.title, "Which color for the button?");
  // Re-sending the same card (same title) still merges, as before.
  assert.equal(patchSync(env, a, { questions: [card("q7", "Which color for the button?", { body: "new info" })] }).code, 0);
  assert.equal(stateOf(a).questions.length, 1);
});

test("next while the bot holds the id lock waits for it instead of reusing its number", async () => {
  const { env, tab, home } = deckHome();
  const a = tab("A");
  // Hold .card-ids.lock for a moment with flock(1), as the bot would.
  writeFileSync(join(home, ".card-ids.json"), JSON.stringify({ top: 9 }));
  const holder = spawn("flock", [join(home, ".card-ids.lock"), "sleep", "1"], { stdio: "ignore" });
  await new Promise((r) => setTimeout(r, 200));
  const t0 = Date.now();
  const r = await patchAsync(env, a, { questions: [card("next", "Waits")] });
  assert.equal(r.code, 0, r.err);
  assert.ok(Date.now() - t0 >= 500, "it waited for the lock");
  assert.deepEqual(JSON.parse(r.out).ids, ["q10"]);
  await new Promise((r) => holder.exitCode !== null ? r() : holder.on("exit", r));
  assert.ok(statSync(join(home, ".card-ids.lock")).isFile());
});
