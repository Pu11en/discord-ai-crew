// Tests for the Deck fixes (specs/deck-fixes): saved LAN token, service script, hidden
// controls setting, canvas link, pictures on cards. Each test gets its own GRILL_HOME.
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn, spawnSync, execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const SERVER = join(here, "..", "server.mjs");
const tmp = (p) => mkdtempSync(join(tmpdir(), p));

function grill() {
  const home = tmp("deck-home-");
  const env = { ...process.env, GRILL_HOME: home };
  const run = (args, opts = {}) => spawnSync(process.execPath, [SERVER, ...args], { encoding: "utf8", env, ...opts });
  const newSession = () => JSON.parse(execFileSync(process.execPath, [SERVER, "new", "--topic", "Deck"], { encoding: "utf8", env, cwd: tmp("deck-proj-") })).session;
  async function serve(session, extra = []) {
    const child = spawn(process.execPath, [SERVER, "serve", "--session", session, ...extra], { env, stdio: ["ignore", "pipe", "pipe"] });
    let out = "", err = "";
    child.stderr.on("data", (d) => (err += d));
    const ready = await new Promise((res, rej) => {
      child.stdout.on("data", (d) => { out += d; const i = out.indexOf("\n"); if (i >= 0) res(JSON.parse(out.slice(0, i))); });
      child.on("exit", (code) => rej(new Error(`serve exited ${code}: ${err}`)));
    });
    const stop = () => new Promise((res) => { if (child.exitCode !== null) return res(); child.on("exit", res); child.kill(); });
    return { ready, stop };
  }
  return { home, env, run, newSession, serve };
}
const tokenOf = (ready) => new URL(ready.url).searchParams.get("t");

// ---- 01 saved LAN token ----
test("token: an exposed serve saves one token in GRILL_HOME and every later serve reuses it", async () => {
  const g = grill();
  const session = g.newSession();
  const a = await g.serve(session, ["--host", "0.0.0.0", "--port", "0"]);
  await a.stop();
  const b = await g.serve(session, ["--host", "0.0.0.0", "--port", "0"]);
  await b.stop();
  const first = new URL(a.ready.lanUrl || a.ready.url);
  const second = new URL(b.ready.lanUrl || b.ready.url);
  const t = first.searchParams.get("t");
  assert.match(t, /^[0-9a-f]{32}$/);
  assert.equal(second.searchParams.get("t"), t, "the restart keeps the same token");
  const file = join(g.home, "lan-token");
  assert.equal(readFileSync(file, "utf8").trim(), t);
  assert.equal(statSync(file).mode & 0o777, 0o600, "only the owner can read the token");
});

test("token --rotate: makes a new token the next serve uses, and never prints it", async () => {
  const g = grill();
  const session = g.newSession();
  const a = await g.serve(session, ["--host", "0.0.0.0", "--port", "0"]); await a.stop();
  const old = new URL(a.ready.lanUrl).searchParams.get("t");
  const r = g.run(["token", "--rotate"]);
  assert.equal(r.status, 0, r.stderr);
  const out = JSON.parse(r.stdout);
  assert.equal(out.rotated, true);
  assert.equal(out.file, join(g.home, "lan-token"));
  const fresh = readFileSync(join(g.home, "lan-token"), "utf8").trim();
  assert.notEqual(fresh, old);
  assert.ok(!r.stdout.includes(fresh) && !r.stdout.includes(old), "the token is not printed");
  const b = await g.serve(session, ["--host", "0.0.0.0", "--port", "0"]); await b.stop();
  assert.equal(new URL(b.ready.lanUrl).searchParams.get("t"), fresh);
  assert.equal(statSync(join(g.home, "lan-token")).mode & 0o777, 0o600);
});

test("token: a saved token readable by others is tightened to owner-only when it is reused", async () => {
  const g = grill();
  const session = g.newSession();
  writeFileSync(join(g.home, "lan-token"), "0123456789abcdef0123456789abcdef\n", { mode: 0o644 });
  const s = await g.serve(session, ["--host", "0.0.0.0", "--port", "0"]); await s.stop();
  assert.equal(new URL(s.ready.lanUrl).searchParams.get("t"), "0123456789abcdef0123456789abcdef");
  assert.equal(statSync(join(g.home, "lan-token")).mode & 0o777, 0o600);
});

test("token: a corrupt token file stops serve with the rotate hint instead of minting a new link", () => {
  const g = grill();
  const session = g.newSession();
  writeFileSync(join(g.home, "lan-token"), "not a token\n");
  const r = g.run(["serve", "--session", session, "--host", "0.0.0.0", "--port", "0"], { timeout: 10_000 });
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /token --rotate/);
  assert.equal(readFileSync(join(g.home, "lan-token"), "utf8"), "not a token\n", "the file is left alone");
});

test("token: a loopback serve has no token and writes no token file", async () => {
  const g = grill();
  const s = await g.serve(g.newSession());
  await s.stop();
  assert.equal(tokenOf(s.ready), null);
  assert.ok(!existsSync(join(g.home, "lan-token")));
});

// ---- 02 service script (print-unit only: tests never touch systemd) ----
const SERVICE = join(here, "..", "deploy", "deck-service.sh");
const service = (args, home = tmp("deck-svc-home-")) => spawnSync("bash", [SERVICE, ...args], { encoding: "utf8", env: { ...process.env, HOME: home, XDG_CONFIG_HOME: join(home, ".config") } });

test("deck-service print-unit: an always-on unit on the given port, session and GRILL_HOME", () => {
  const g = grill();
  const session = g.newSession();
  const r = service(["print-unit", "--name", "deck-x", "--session", session, "--port", "8793", "--grill-home", g.home]);
  assert.equal(r.status, 0, r.stderr);
  const unit = r.stdout;
  assert.match(unit, /^Restart=on-failure$/m);
  assert.match(unit, new RegExp(`^ExecStart="[^"]+/node" "${SERVER.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}" serve --session "${session}" --lan --port 8793$`, "m"));
  assert.match(unit, new RegExp(`^Environment="GRILL_HOME=${g.home}"$`, "m"));
  assert.match(unit, new RegExp(`^StandardOutput=append:${session}/serve.log$`, "m"), "stdout to a file, so the page does not claim a listener");
  assert.match(unit, /^WantedBy=default.target$/m);
  assert.doesNotMatch(unit, /8790/);
});

test("deck-service: refuses the live Deck's name and port, and needs a session and port", () => {
  const g = grill();
  const session = g.newSession();
  const home = tmp("deck-svc-home-");
  for (const args of [
    ["install", "--name", "grill-page", "--session", session, "--port", "8793"],
    ["install", "--session", session, "--port", "8790"],
    ["print-unit", "--session", session, "--port", "08790"],
    ["print-unit", "--session", session, "--port", "70000"],
    ["print-unit", "--session", session],
    ["print-unit", "--port", "8793"],
    ["print-unit", "--session", session, "--port", "http"],
  ]) {
    const r = service(args, home);
    assert.equal(r.status, 2, `${args.join(" ")} must be refused`);
    assert.match(r.stderr, /^deck-service: /);
  }
  assert.ok(!existsSync(join(home, ".config", "systemd")), "nothing was written");
});

// ---- 03 controls setting (ui.json) ----
test("ui: controls are hidden by default; ui --controls shown flips the served page; /theme keeps it", async () => {
  const g = grill();
  const session = g.newSession();
  const s = await g.serve(session);
  const page = async () => (await fetch(s.ready.url)).text();
  try {
    assert.match(await page(), /<html lang="en" data-theme="system" data-controls="hidden"[ >]/);
    let r = g.run(["ui", "--controls", "shown"]);
    assert.equal(r.status, 0, r.stderr);
    assert.deepEqual(JSON.parse(r.stdout), { theme: "system", controls: "shown" });
    assert.match(await page(), /data-controls="shown"/, "no restart needed");
    const t = await fetch(s.ready.url + "theme", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ theme: "dark" }) });
    assert.equal(t.status, 200);
    assert.deepEqual(JSON.parse(readFileSync(join(g.home, "ui.json"), "utf8")), { theme: "dark", controls: "shown" }, "saving the theme keeps the controls choice");
    assert.match(await page(), /data-theme="dark" data-controls="shown"/);
    r = g.run(["ui", "--controls", "hidden"]);
    assert.equal(JSON.parse(r.stdout).controls, "hidden");
    assert.equal(JSON.parse(readFileSync(join(g.home, "ui.json"), "utf8")).theme, "dark", "and the other way round");
  } finally { await s.stop(); }
});

test("ui: an unknown controls value is refused and ui.json is left alone", () => {
  const g = grill();
  const r = g.run(["ui", "--controls", "maybe"]);
  assert.equal(r.status, 2);
  assert.match(r.stderr, /--controls must be hidden or shown/);
  assert.ok(!existsSync(join(g.home, "ui.json")));
});

// ---- 04 canvas link ----
test("patch canvas: an absolute http(s) URL is kept, anything else is refused, null removes it", () => {
  const g = grill();
  const session = g.newSession();
  const patch = (p) => g.run(["patch", "--session", session], { input: JSON.stringify(p) });
  const canvas = () => JSON.parse(readFileSync(join(session, "state.json"), "utf8")).canvas;
  for (const good of ["https://excalidraw.com/#room=abc,def", "http://10.20.30.66:3000/board"]) {
    const r = patch({ canvas: good });
    assert.equal(r.status, 0, r.stderr);
    assert.equal(canvas(), good);
  }
  for (const badValue of ["javascript:alert(1)", "ftp://x.example/a", "/board", "https://a.example/x y", 'https://a.example/"x', 42, { url: "https://a.example" }]) {
    const r = patch({ canvas: badValue });
    assert.notEqual(r.status, 0, `${JSON.stringify(badValue)} must be refused`);
    assert.match(r.stderr, /canvas must be an absolute http\(s\) URL/);
    assert.equal(canvas(), "http://10.20.30.66:3000/board", "state.json unchanged");
  }
  assert.equal(patch({ canvas: null }).status, 0);
  assert.equal(canvas(), undefined);
});

// ---- 05 pictures on cards ----
// A 1x1 PNG, and an SVG that would run script if it were ever treated as a page.
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=", "base64");
const SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><script>fetch("/state")</script><rect width="10" height="10"/></svg>';
const question = (extra) => ({ id: "q1", round: 1, title: "Pick", rec: { text: "x", why: "y" }, ...extra });

test("patch image: a picture in the session folder is kept; names with folders, dots, other types or no file are refused", () => {
  const g = grill();
  const session = g.newSession();
  writeFileSync(join(session, "sketch.png"), PNG);
  writeFileSync(join(dirname(session), "outside.png"), PNG);
  symlinkSync(join(session, "state.json"), join(session, "inside.png"));
  const patch = (p) => g.run(["patch", "--session", session], { input: JSON.stringify(p) });
  const image = () => JSON.parse(readFileSync(join(session, "state.json"), "utf8")).questions[0]?.image;
  let r = patch({ questions: [question({ image: "sketch.png" })] });
  assert.equal(r.status, 0, r.stderr);
  assert.equal(image(), "sketch.png");
  for (const [name, why] of [["../outside.png", /must be a file name in the session folder/], ["sub/sketch.png", /must be a file name/], [".hidden.png", /must be a file name/],
    ["notes.gif", /must be a file name/], ["state.json", /must be a file name/], ["inside.png", /no file inside\.png/], [7, /must be a file name/], ["missing.webp", /no file missing\.webp/]]) {
    r = patch({ questions: [{ id: "q1", image: name }] });
    assert.notEqual(r.status, 0, `${name} must be refused`);
    assert.match(r.stderr, why);
    assert.equal(image(), "sketch.png", "state.json unchanged");
  }
  assert.equal(patch({ questions: [{ id: "q1", image: null }] }).status, 0);
  assert.equal(image(), undefined, "null removes the picture");
});

test("patch imageLink: an http(s) link for the picture is kept; anything else is refused; null removes it", () => {
  const g = grill();
  const session = g.newSession();
  writeFileSync(join(session, "sketch.png"), PNG);
  const patch = (p) => g.run(["patch", "--session", session], { input: JSON.stringify(p) });
  const link = () => JSON.parse(readFileSync(join(session, "state.json"), "utf8")).questions[0]?.imageLink;
  const board = "http://localhost:3003/boards/97acbdcf419c9c232481815a?focus=onechat_*";
  let r = patch({ questions: [question({ image: "sketch.png", imageLink: board })] });
  assert.equal(r.status, 0, r.stderr);
  assert.equal(link(), board);
  for (const bad of ["javascript:alert(1)", "/boards/x", "boards", 7, "data:text/html,hi"]) {
    r = patch({ questions: [{ id: "q1", imageLink: bad }] });
    assert.notEqual(r.status, 0, `${bad} must be refused`);
    assert.match(r.stderr, /imageLink must be an absolute http\(s\) URL/);
    assert.equal(link(), board, "state.json unchanged");
  }
  assert.equal(patch({ questions: [{ id: "q1", imageLink: null }] }).status, 0);
  assert.equal(link(), undefined, "null removes the link");
});

test("GET /image: serves pictures from the session folder with the right type, refuses every escape", async () => {
  const g = grill();
  const session = g.newSession();
  writeFileSync(join(session, "sketch.png"), PNG);
  writeFileSync(join(session, "flow.SVG"), SVG);
  writeFileSync(join(dirname(session), "secret.png"), "outside");
  symlinkSync(join(dirname(session), "secret.png"), join(session, "link.png"));
  symlinkSync(join(session, "state.json"), join(session, "inside.png"));
  const s = await g.serve(session);
  try {
    let r = await fetch(s.ready.url + "image/sketch.png");
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("content-type"), "image/png");
    assert.deepEqual(Buffer.from(await r.arrayBuffer()), PNG);
    r = await fetch(s.ready.url + "image/flow.SVG");
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("content-type"), "image/svg+xml");
    assert.equal(r.headers.get("x-content-type-options"), "nosniff");
    assert.match(r.headers.get("content-security-policy"), /default-src 'none'.*sandbox/, "an SVG opened on its own runs no script");
    for (const p of ["image/..%2Fsecret.png", "image/%2e%2e%2fsecret.png", "image/link.png", "image/inside.png", "image/state.json", "image/events.jsonl", "image/missing.png", "image/%E0%A4%A.png", "image/"]) {
      r = await fetch(s.ready.url + p);
      assert.equal(r.status, 404, `${p} is not served`);
      assert.doesNotMatch(await r.text(), /outside|questions/);
    }
    assert.equal((await fetch(s.ready.url + "state")).status, 200, "the server is still up after every refusal");
  } finally { await s.stop(); }
});

test("GET /image on the LAN needs the token like every other path", async () => {
  const g = grill();
  const session = g.newSession();
  writeFileSync(join(session, "sketch.png"), PNG);
  const s = await g.serve(session, ["--lan", "--port", "0"]);
  try {
    const lan = new URL(s.ready.lanUrl);
    assert.equal((await fetch(`${lan.origin}/image/sketch.png`)).status, 403);
    assert.equal((await fetch(`${lan.origin}/image/sketch.png?t=wrong`)).status, 403);
    assert.equal((await fetch(`${lan.origin}/image/sketch.png${lan.search}`)).status, 200);
  } finally { await s.stop(); }
});
