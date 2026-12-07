// Tests for Deck tabs (specs/deck-tabs): `serve --deck` shows every session in GRILL_HOME, one tab
// per project folder, with the cards of all that project's sessions. Each test gets its own GRILL_HOME.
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

test("deck: one tab per project folder, newest first; two sessions of one folder share a tab", async () => {
  const d = deckHome();
  const relay = d.folder("relay"), shop = d.folder("shop");
  const r1 = d.newSession(relay, "Jog"); d.patch(r1, { questions: [q("q1"), q("q2", { status: "answered", answer: { kind: "accept", option: "A" } })] });
  await sleep(1100); // session ids are per second
  const r2 = d.newSession(relay, "Open decisions"); d.patch(r2, { questions: [q("q1"), q("q3")] });
  await sleep(1100);
  const s1 = d.newSession(shop, "Shop"); d.patch(s1, { questions: [q("q1")] });
  const srv = await d.serve();
  try {
    const { projects, home } = await srv.getJson("/projects");
    assert.equal(home, d.home);
    assert.deepEqual(projects.map((p) => [p.name, p.sessions, p.open, p.total]), [["shop", 1, 1, 1], ["relay", 2, 3, 4]]);
    assert.equal(projects[1].folder, relay);
  } finally { await srv.stop(); }
});

test("deck: a tab merges every session's cards with unique ids, labels and session order", async () => {
  const d = deckHome();
  const relay = d.folder("relay");
  const r1 = d.newSession(relay, "Jog");
  d.patch(r1, { canvas: "https://example.com/board", questions: [q("q1"), q("q2", { deps: ["q1"] })], terms: [{ term: "Jog", def: "old" }] });
  await sleep(1100);
  const r2 = d.newSession(relay, "Open decisions");
  d.patch(r2, { intent: "everything open", note: "wave 1 building", questions: [q("q1", { round: 2 })], terms: [{ term: "Jog", def: "new" }] });
  const srv = await d.serve();
  try {
    const { projects } = await srv.getJson("/projects");
    const s = await srv.getJson(`/state?p=${encodeURIComponent(projects[0].key)}`);
    const id1 = basename(r1), id2 = basename(r2);
    assert.deepEqual(s.questions.map((x) => [x.id, x.label, x.sess]), [[`q1@${id1}`, "q1", 0], [`q2@${id1}`, "q2", 0], [`q1@${id2}`, "q1", 1]]);
    assert.deepEqual(s.questions[1].deps, [`q1@${id1}`], "deps point at the same session's card");
    assert.equal(s.topic, "Open decisions", "the newest open session speaks for the tab");
    assert.equal(s.intent, "everything open");
    assert.equal(s.note, "wave 1 building");
    assert.equal(s.canvas, "https://example.com/board", "an older session's canvas is used when the lead has none");
    assert.equal(s.project, relay);
    assert.equal(s.created, `deck:${projects[0].key}`);
    assert.deepEqual(s.terms, [{ term: "Jog", def: "new" }], "terms merge, the newer session wins");
    assert.deepEqual(s.sessions.map((x) => [x.id, x.order, x.topic]), [[id1, 0, "Jog"], [id2, 1, "Open decisions"]]);
    assert.equal(s.finished, undefined);
    // The lead's own canvas wins over an older one.
    d.patch(r2, { canvas: "https://example.com/newer" });
    assert.equal((await srv.getJson(`/state?p=${encodeURIComponent(projects[0].key)}`)).canvas, "https://example.com/newer");
  } finally { await srv.stop(); }
});

test("deck: a closed (finished) session's open cards stay on the tab and do not lock it", async () => {
  const d = deckHome();
  const relay = d.folder("relay");
  const r1 = d.newSession(relay, "Old"); d.patch(r1, { questions: [q("q1"), q("q9")] });
  d.patch(r1, { finished: { doc: "docs/old.md" } });
  await sleep(1100);
  const r2 = d.newSession(relay, "New"); d.patch(r2, { questions: [q("q1", { status: "answered", answer: { kind: "accept", option: "A" } })] });
  const srv = await d.serve();
  try {
    const s = await srv.getJson("/state");
    assert.equal(s.finished, undefined, "one unfinished session keeps the tab open");
    const open = s.questions.filter((x) => x.status === "open").map((x) => x.id);
    assert.deepEqual(open, [`q1@${basename(r1)}`, `q9@${basename(r1)}`]);
    assert.equal(s.topic, "New");
    d.patch(r2, { finished: { doc: "docs/new.md" } });
    const after = await srv.getJson("/state");
    assert.equal(after.finished.doc, "docs/new.md", "every session finished: the tab is finished");
  } finally { await srv.stop(); }
});

test("deck: a new session in a new folder (eBay) shows as its own tab while the server runs", async () => {
  const d = deckHome();
  const relay = d.folder("relay"); d.patch(d.newSession(relay), { questions: [q("q1")] });
  const srv = await d.serve();
  try {
    assert.deepEqual((await srv.getJson("/projects")).projects.map((p) => p.name), ["relay"]);
    const ebay = d.folder("eBay");
    const e = d.newSession(ebay, "Listings");
    d.patch(e, { questions: [q("q1", { title: "Which listing template?" })] });
    const { projects } = await srv.getJson("/projects");
    assert.deepEqual(projects.map((p) => [p.name, p.open]), [["eBay", 1], ["relay", 1]]);
    const s = await srv.getJson(`/state?p=${encodeURIComponent(projects[0].key)}`);
    assert.deepEqual(s.questions.map((x) => x.title), ["Which listing template?"]);
  } finally { await srv.stop(); }
});

test("deck: /state without p is the first tab, an unknown p is 404, no sessions is 404 and an empty list", async () => {
  const d = deckHome();
  let srv = await d.serve();
  try {
    assert.deepEqual((await srv.getJson("/projects")).projects, []);
    assert.equal((await srv.get("/state")).status, 404);
  } finally { await srv.stop(); }
  d.patch(d.newSession(d.folder("relay")), { questions: [q("q1")] });
  srv = await d.serve();
  try {
    assert.equal((await srv.getJson("/state")).deck.name, "relay");
    assert.equal((await srv.get("/state?p=nope")).status, 404);
    assert.equal((await srv.get("/listener?p=nope")).status, 404);
  } finally { await srv.stop(); }
});

test("deck: Send goes to the session that owns each card, with the card's own id", async () => {
  const d = deckHome();
  const relay = d.folder("relay");
  const r1 = d.newSession(relay, "Old"); d.patch(r1, { questions: [q("q1")] });
  await sleep(1100);
  const r2 = d.newSession(relay, "New"); d.patch(r2, { questions: [q("q1")] });
  writeFileSync(join(r2, "events.jsonl"), JSON.stringify({ type: "send", seq: 4, actions: [{ type: "finish" }] }) + "\n");
  const srv = await d.serve();
  try {
    const key = (await srv.getJson("/projects")).projects[0].key;
    const id1 = basename(r1), id2 = basename(r2);
    const r = await srv.post(`/send?p=${encodeURIComponent(key)}`, { actions: [
      { q: `q1@${id1}`, type: "answer", kind: "option", option: "B" }, { q: `q1@${id2}`, type: "thread", text: "hi" }, { type: "visualize", subagent: true },
    ] });
    const j = await r.json();
    assert.equal(r.status, 200, JSON.stringify(j));
    assert.deepEqual(j.seqs, { [id1]: 1, [id2]: 5 }, "each session numbers its own sends");
    assert.equal(j.seq, 5);
    const ev = (s) => readFileSync(join(s, "events.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l)).pop();
    assert.deepEqual(ev(r1).actions, [{ q: "q1", type: "answer", kind: "option", option: "B" }]);
    assert.equal(ev(r1).session, r1);
    assert.deepEqual(ev(r2).actions, [{ q: "q1", type: "thread", text: "hi" }, { type: "visualize", subagent: true }], "an action without a card goes to the lead");
    const pending = d.run(["pending", "--session", r1]);
    assert.match(pending.stdout, /"option":"B"/, "the agent's own pending sees it");
    const bad = await srv.post(`/send?p=${encodeURIComponent(key)}`, { actions: [{ q: "q1@19990101-000000", type: "thread", text: "x" }] });
    assert.equal(bad.status, 400);
    const cross = await fetch(new URL(`/send?p=${encodeURIComponent(key)}`, srv.ready.url), { method: "POST", headers: { origin: "http://evil.example" }, body: JSON.stringify({ actions: [{ type: "finish" }] }) });
    assert.equal(cross.status, 403);
  } finally { await srv.stop(); }
});

test("deck: pictures are served from the card's own session folder; nothing outside it", async () => {
  const d = deckHome();
  const relay = d.folder("relay");
  const r1 = d.newSession(relay);
  writeFileSync(join(r1, "plan.svg"), '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>');
  d.patch(r1, { questions: [q("q1", { image: "plan.svg" })] });
  const srv = await d.serve();
  try {
    const s = await srv.getJson("/state");
    const id1 = basename(r1);
    assert.equal(s.questions[0].image, `${id1}/plan.svg`);
    const ok = await srv.get(`/image/${encodeURIComponent(s.questions[0].image)}`);
    assert.equal(ok.status, 200);
    assert.equal(ok.headers.get("content-type"), "image/svg+xml");
    assert.equal(ok.headers.get("x-content-type-options"), "nosniff");
    for (const bad of [`${id1}%2Fstate.json`, `${id1}%2F..%2F..%2Flan-token`, "plan.svg", `19990101-000000%2Fplan.svg`]) {
      assert.equal((await srv.get(`/image/${bad}`)).status, 404, bad);
    }
  } finally { await srv.stop(); }
});

test("deck: the visual and the listener come from the tab's sessions", async () => {
  const d = deckHome();
  const relay = d.folder("relay");
  const r1 = d.newSession(relay);
  writeFileSync(join(r1, "visual.html"), "<p>v1</p>");
  d.patch(r1, { visual: { kind: "diagram", version: 1 }, questions: [q("q1")] });
  await sleep(1100);
  const r2 = d.newSession(relay); d.patch(r2, { questions: [q("q1")] });
  const srv = await d.serve();
  try {
    const s = await srv.getJson("/state");
    assert.equal(s.visual.version, 1, "the lead has no visual, so the newest session with one shows");
    assert.equal(s.deck.visual, basename(r1));
    const v = await srv.get("/visual?v=1");
    assert.equal(v.status, 200);
    assert.equal(await v.text(), "<p>v1</p>");
    assert.equal(v.headers.get("content-security-policy"), "sandbox allow-scripts");
    const l = await srv.getJson("/listener");
    assert.equal(l.session, r2, "the lead's listener");
    assert.equal(l.listening, true, "a fresh patch counts as a sign of life");
  } finally { await srv.stop(); }
});

test("deck: the page knows it is a deck; a one-session serve does not", async () => {
  const d = deckHome();
  const s = d.newSession(d.folder("relay")); d.patch(s, { questions: [q("q1")] });
  const srv = await d.serve();
  try {
    assert.match(await (await srv.get("/")).text(), /data-deck="tabs"/);
  } finally { await srv.stop(); }
  const child = spawn(process.execPath, [SERVER, "serve", "--session", s, "--port", "0"], { env: d.env, stdio: ["ignore", "pipe", "ignore"] });
  const url = await new Promise((res) => { let b = ""; child.stdout.on("data", (x) => { b += x; const i = b.indexOf("\n"); if (i >= 0) res(JSON.parse(b.slice(0, i)).url); }); });
  try {
    const html = await (await fetch(url)).text();
    assert.match(html, /data-deck=""/);
    assert.equal((await fetch(new URL("/projects", url))).status, 404, "a one-session serve has no tabs");
  } finally { child.kill(); }
});

test("deck: the LAN token guards every deck route; the saved token is reused", async () => {
  const d = deckHome();
  d.patch(d.newSession(d.folder("relay")), { questions: [q("q1")] });
  const srv = await d.serve(["--host", "0.0.0.0"]);
  try {
    const lan = new URL(srv.ready.lanUrl || srv.ready.url);
    const t = lan.searchParams.get("t");
    assert.equal(t, readFileSync(join(d.home, "lan-token"), "utf8").trim());
    // From loopback the token is not needed (as in one-session mode); a LAN address needs it.
    if (srv.ready.lanUrl) {
      const host = lan.host;
      assert.equal((await fetch(`http://${host}/projects`)).status, 403);
      assert.equal((await fetch(`http://${host}/projects?t=${t}`)).status, 200);
      assert.equal((await fetch(`http://${host}/state?t=${t}`)).status, 200);
    }
  } finally { await srv.stop(); }
});

test("deck: --deck with --session is refused; --detach writes deck-server.json, url --deck prints it", async () => {
  const d = deckHome();
  const s = d.newSession(d.folder("relay"));
  const both = d.run(["serve", "--deck", "--session", s]);
  assert.notEqual(both.status, 0);
  assert.match(both.stderr, /not both/);
  const a = d.run(["serve", "--deck", "--port", "0", "--detach"]);
  assert.equal(a.status, 0, a.stderr);
  const ready = JSON.parse(a.stdout);
  try {
    assert.equal(ready.deck, d.home);
    assert.ok(existsSync(join(d.home, "deck-server.json")));
    assert.ok(existsSync(join(d.home, "deck-serve.log")));
    const again = JSON.parse(d.run(["serve", "--deck", "--port", "0", "--detach"]).stdout);
    assert.equal(again.already, true, "a running deck is reported, not doubled");
    const u = d.run(["url", "--deck"]);
    assert.equal(u.stdout.trim(), ready.url);
  } finally { try { process.kill(ready.pid); } catch { /* gone */ } }
});

test("deck: a send from the Deck wakes the session's own server and never reuses a seq", async () => {
  const d = deckHome();
  const s = d.newSession(d.folder("relay")); d.patch(s, { questions: [q("q1")] });
  const one = spawn(process.execPath, [SERVER, "serve", "--session", s, "--port", "0"], { env: d.env, stdio: ["ignore", "pipe", "ignore"] });
  const lines = [];
  let buf = "";
  const url = await new Promise((res) => one.stdout.on("data", (x) => {
    buf += x; let i;
    while ((i = buf.indexOf("\n")) >= 0) { const l = JSON.parse(buf.slice(0, i)); buf = buf.slice(i + 1); if (l.type === "ready") res(l.url); else lines.push(l); }
  }));
  const srv = await d.serve();
  try {
    const key = (await srv.getJson("/projects")).projects[0].key;
    assert.equal((await srv.post("/send", { actions: [{ type: "finish" }] })).status, 400, "a send must name its tab");
    const r = await (await srv.post(`/send?p=${encodeURIComponent(key)}`, { actions: [{ q: `q1@${basename(s)}`, type: "thread", text: "from the deck" }] })).json();
    assert.equal(r.seq, 1);
    for (let i = 0; i < 40 && !lines.length; i++) await sleep(100);
    assert.deepEqual(lines.map((l) => [l.seq, l.actions[0].text]), [[1, "from the deck"]], "the one-session server printed the Deck's send");
    const own = await (await fetch(new URL("/send", url), { method: "POST", body: JSON.stringify({ actions: [{ q: "q1", type: "thread", text: "from its page" }] }) })).json();
    assert.equal(own.seq, 2, "the next send takes the next number");
    // A Deck send right before the page's own send (inside the 1 s echo gap) is still printed first.
    await srv.post(`/send?p=${encodeURIComponent(key)}`, { actions: [{ q: `q1@${basename(s)}`, type: "thread", text: "deck again" }] });
    const own2 = await (await fetch(new URL("/send", url), { method: "POST", body: JSON.stringify({ actions: [{ q: "q1", type: "thread", text: "page again" }] }) })).json();
    assert.equal(own2.seq, 4);
    await sleep(1300);
    assert.deepEqual(lines.map((l) => l.seq), [1, 2, 3, 4], "every send printed once, in order");
  } finally { await srv.stop(); one.kill(); }
});

test("deck-service print-unit --deck: one always-on unit for every project, output in GRILL_HOME", () => {
  const d = deckHome();
  const SERVICE = join(here, "..", "deploy", "deck-service.sh");
  const r = spawnSync("bash", [SERVICE, "print-unit", "--deck", "--port", "8794", "--grill-home", d.home], { encoding: "utf8" });
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stdout, /serve --deck --lan --port 8794\n/);
  assert.match(r.stdout, new RegExp(`StandardOutput=append:${d.home}/deck-serve.log\\n`));
  assert.match(r.stdout, new RegExp(`Environment="GRILL_HOME=${d.home}"`));
  assert.match(r.stdout, /Restart=on-failure/);
  const s = d.newSession(d.folder("relay"));
  const both = spawnSync("bash", [SERVICE, "print-unit", "--deck", "--session", s, "--port", "8794"], { encoding: "utf8" });
  assert.notEqual(both.status, 0);
  assert.match(both.stderr, /not both/);
  const live = spawnSync("bash", [SERVICE, "print-unit", "--deck", "--port", "8790"], { encoding: "utf8" });
  assert.notEqual(live.status, 0, "still refuses the old live port");
});

test("deck: each tab shows its crew word right next to the folder name (crews.json in GRILL_HOME)", async () => {
  // Casey (5 Dec): "whenever you show the project folder name, the tag needs to be right next to it".
  const d = deckHome();
  const harbor = d.folder("blue-harbor"), shop = d.folder("Shop");
  d.patch(d.newSession(harbor, "Blue Harbor"), { questions: [q("q1")] });
  await sleep(1100);
  d.patch(d.newSession(shop, "Shop"), { questions: [q("q1")] });
  writeFileSync(join(d.home, "crews.json"), JSON.stringify({ "blue-harbor": "Vega", shop: "Pavo" }));
  const srv = await d.serve();
  try {
    const { projects } = await srv.getJson("/projects");
    assert.deepEqual(projects.map((p) => [p.name, p.crew]), [["Shop (Pavo)", "Pavo"], ["blue-harbor (Vega)", "Vega"]]);
    const st = await srv.getJson(`/state?p=${encodeURIComponent(projects[1].key)}`);
    assert.equal(st.deck.name, "blue-harbor (Vega)");
    // A changed file is read again; a broken or missing one leaves plain folder names.
    writeFileSync(join(d.home, "crews.json"), "{nope");
    await sleep(20);
    assert.deepEqual((await srv.getJson("/projects")).projects.map((p) => p.name), ["Shop", "blue-harbor"]);
  } finally { await srv.stop(); }
});
