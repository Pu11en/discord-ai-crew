// Tests for the Answer first tab: every project's open cards in one list, most urgent first (Casey, 7 Dec 2026).
// Each server test gets its own GRILL_HOME.
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn, spawnSync, execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname, basename } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const SERVER = join(here, "..", "server.mjs");
const tmp = (p) => mkdtempSync(join(tmpdir(), p));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function deckHome() {
  const home = tmp("deck-tabs-home-");
  const env = { ...process.env, GRILL_HOME: home };
  const run = (args, opts = {}) => spawnSync(process.execPath, [SERVER, ...args], { encoding: "utf8", env, ...opts });
  // A project folder named `name` (outside git, so the folder itself is the project).
  const folder = (name) => { const d = join(tmp("deck-tabs-proj-"), name); mkdirSync(d); return d; };
  const newSession = (cwd, topic = "Deck") => JSON.parse(execFileSync(process.execPath, [SERVER, "new", "--topic", topic], { encoding: "utf8", env, cwd })).session;
  const patch = (session, p) => { const r = run(["patch", "--session", session], { input: JSON.stringify(p) }); assert.equal(r.status, 0, r.stderr); };
  async function serve(extra = []) {
    const child = spawn(process.execPath, [SERVER, "serve", "--deck", "--port", "0", ...extra], { env, stdio: ["ignore", "pipe", "pipe"] });
    let out = "", err = "";
    child.stderr.on("data", (d) => (err += d));
    const ready = await new Promise((res, rej) => {
      child.stdout.on("data", (d) => { out += d; const i = out.indexOf("\n"); if (i >= 0) res(JSON.parse(out.slice(0, i))); });
      child.on("exit", (code) => rej(new Error(`serve exited ${code}: ${err}`)));
    });
    const base = new URL(ready.url);
    const get = (p) => fetch(new URL(p, base));
    const getJson = async (p) => { const r = await get(p); assert.equal(r.status, 200, `${p} -> ${r.status}`); return r.json(); };
    const post = (p, body) => fetch(new URL(p, base), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const stop = () => new Promise((res) => { if (child.exitCode !== null) return res(); child.on("exit", res); child.kill(); });
    return { ready, get, getJson, post, stop };
  }
  return { home, env, run, folder, newSession, patch, serve };
}
const q = (id, extra = {}) => ({ id, round: 1, title: `Card ${id}`, rec: { option: "A", why: "w" }, options: [{ k: "A", text: "a" }, { k: "B", text: "b" }], ...extra });
import { rankCards, daysNamed, timesNamed } from "../answer-first.mjs";

const MON = new Date(2026, 11, 7, 0, 30); // Monday 7 Dec 2026 local
const card = (id, project, title, extra = {}) => ({ id, label: id, project, title, body: "", status: "open", options: [{ k: "A" }, { k: "B" }], ...extra });

test("answer first: reads today's and tomorrow's day words and times, not stale ones", () => {
  assert.deepEqual(daysNamed("What should Monday's 15 minutes with Dana end with?", MON), [0]);
  assert.deepEqual(daysNamed("Send it Monday, Dec 7 at 7:30 am", MON), [0]);
  assert.deepEqual(daysNamed("before the 8 December call", MON), [1]);
  assert.deepEqual(daysNamed("no reply since Tuesday, November 10; last Monday too", MON), [], "past dates and looking back do not count");
  assert.deepEqual(daysNamed("checked on 5 Dec, today", MON), [], "'today' on an undated card is not trusted");
  assert.deepEqual(timesNamed("at 9:30 am, or 1 pm, or 13:15"), [570, 780, 795]);
});

test("answer first: today's meeting cards first (soonest first), then blockers, then the rest oldest first; questions before facts", () => {
  const cards = [
    card("q9", "misc", "What colour for the logo?"),
    card("q3", "misc", "Older idea to look at"),
    card("q20", "north", "What should the 1 pm meeting with Sam end with?"),
    card("q21", "north", "Before the meeting, what should I dig up for Sam?"),
    card("q22", "north", "Should Sam's research be ready before Monday's 1 pm meeting?"),
    card("q5", "west", "Monday's meeting link", { level: "skim", options: [{ k: "A" }], body: "Monday 9:30 am" }),
    card("q6", "west", "What should Monday's 15 minutes with Dana end with?"),
    card("q7", "west", "By what time do you want the pack?", { body: "Dana's meeting is at 9:30 am." }),
    card("q8", "east", "Which Firecrawl plan should we pay for?", { levelReason: "money" }),
    card("q2", "east", "Alex's audit page is live", { level: "skim", options: [{ k: "A" }] }),
  ];
  const r = rankCards(cards, MON);
  assert.deepEqual(r.map((x) => x.id), ["q6", "q7", "q5", "q20", "q21", "q22", "q8", "q3", "q9", "q2"]);
  assert.deepEqual(r.map((x) => x.tier), ["soon", "soon", "soon", "soon", "soon", "soon", "blocks", "rest", "rest", "rest"]);
  assert.equal(r[0].why, "Today, 9:30 am: answer before then");
  assert.equal(r[2].why, "Today, 9:30 am: read before then");
  assert.equal(r[3].why, "Today, 1 pm: answer before then");
  assert.equal(r[6].why, "Money is on the line");
  // An hour after the meeting its cards are no longer "soon".
  const later = rankCards(cards, new Date(2026, 11, 7, 10, 45));
  assert.deepEqual(later.filter((x) => x.tier === "soon").map((x) => x.id), ["q20", "q21", "q22"]);
});

const TOMORROW = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][(new Date().getDay() + 1) % 7];
test("answer first tab: listed first, ranked across projects, with crew words; answering saves on the card's own project session", async () => {
  const d = deckHome();
  const west = d.folder("sunny-rentals"), east = d.folder("blue-harbor");
  const sWest = d.newSession(west, "Dana");
  d.patch(sWest, { questions: [q("q1", { title: "Pick a logo colour" }), q("q2", { title: `What should ${TOMORROW}'s meeting with Dana end with?`, body: `${TOMORROW} 9:30 am` }),
    q("q3", { title: "Done one", status: "answered", answer: { kind: "accept", option: "A" } })] });
  await sleep(1100);
  const sEast = d.newSession(east, "East");
  d.patch(sEast, { questions: [q("q1", { title: "Which plan should we pay for?" })] });
  writeFileSync(join(d.home, "crews.json"), JSON.stringify({ "sunny-rentals": "Pavo", "blue-harbor": "Vega" }));
  const srv = await d.serve();
  try {
    const list = await srv.getJson("/projects");
    assert.deepEqual(list.answerFirst, { key: "answer-first", name: "Answer first", open: 3 });
    assert.equal(list.projects.length, 2, "project tabs are unchanged");
    const st = await srv.getJson("/state?p=answer-first");
    assert.equal(st.ranked, true);
    const eastKey = list.projects.find((p) => p.crew === "Vega").key, westKey = list.projects.find((p) => p.crew === "Pavo").key;
    const order = st.questions.map((x) => `${x.crew}:${x.label}`);
    assert.deepEqual(order, ["Pavo:q2", "Vega:q1", "Pavo:q1"], "tomorrow's meeting, then money, then the rest");
    assert.ok(!order.includes("Pavo:q3"), "answered cards stay off");
    assert.ok(st.questions.every((x) => typeof x.why === "string" && x.why));
    const deepCard = st.questions.find((x) => x.crew === "Vega");
    assert.equal(deepCard.id, `q1@${basename(sEast)}@${eastKey}`);
    const r = await srv.post("/send?p=answer-first", { actions: [{ q: deepCard.id, type: "answer", kind: "option", option: "B" }] });
    const j = await r.json();
    assert.equal(r.status, 200, JSON.stringify(j));
    assert.deepEqual(j.seqs, { [`${basename(sEast)}@${eastKey}`]: 1 });
    const ev = readFileSync(join(sEast, "events.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l)).pop();
    assert.deepEqual(ev.actions, [{ q: "q1", type: "answer", kind: "option", option: "B" }], "same send line the project's own tab writes");
    assert.equal(ev.session, sEast);
    assert.ok(!existsSync(join(sWest, "events.jsonl")) || !readFileSync(join(sWest, "events.jsonl"), "utf8").includes('"B"'));
    assert.match(d.run(["pending", "--session", sEast]).stdout, /"option":"B"/, "the project's agent sees it");
    assert.equal((await srv.post("/send?p=answer-first", { actions: [{ type: "finish" }] })).status, 400, "no project-less actions here");
    assert.equal((await srv.post("/send?p=answer-first", { actions: [{ q: `q1@19990101-000000@${eastKey}`, type: "thread", text: "x" }] })).status, 400, "unknown session");
    assert.equal((await srv.post("/send?p=answer-first", { actions: [{ q: `q1@${basename(sEast)}@nope`, type: "thread", text: "x" }] })).status, 400, "unknown project");
    assert.equal((await srv.post("/send?p=answer-first", { actions: [{ q: `q1@${basename(sWest)}@${westKey}`, type: "thread", text: "x" }] })).status, 200);
  } finally { await srv.stop(); }
});

test("cards marked first: N go above everything, lowest N first (Casey, 9 Dec)", () => {
  const now = new Date(2026, 11, 9, 12, 0);
  const out = rankCards([
    { id: "q1", project: "a", title: "Meeting with Tom on Dec 9 at 1 pm", options: [{}, {}] },
    { id: "q2", project: "a", title: "Plain card", options: [{}, {}], first: 2 },
    { id: "q3", project: "b", title: "Another", options: [{}, {}], first: 1, firstWhy: "Going live waits on this" },
  ], now);
  assert.deepEqual(out.map((q) => q.id), ["q3", "q2", "q1"]);
  assert.equal(out[0].why, "Going live waits on this");
});
