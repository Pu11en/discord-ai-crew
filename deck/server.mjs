#!/usr/bin/env node
// grill-with-ui server. Plain Node, no dependencies, no build step.
//
//   new      --topic T [--intent I] [--doc P]         create a session folder under GRILL_HOME, print {session,key,project,id,doc,intent}
//   serve    --session DIR [--port N] [--host ADDR | --lan] [--open | --open-command P] [--detach]
//                                                   serve the page; append each Send to events.jsonl AND print the same
//                                                   line to stdout (this process is the agent's Monitor command).
//                                                   Without --port it retries the port it used last time, then falls
//                                                   back to an ephemeral one, so an open tab survives a restart.
//                                                   Loopback is the default: --lan listens on all interfaces and
//                                                   prints a LAN URL next to the localhost one; --host ADDR is the
//                                                   escape hatch. --open attempts to open the live page in a browser
//                                                   (best effort, never fails setup); --open-command P runs P with
//                                                   the URL as its argument instead of the OS opener.
//                                                   For --detach startup and reuse, see SKILL.md (Wait mode).
//   serve    --deck [--port N] [--host ADDR | --lan] [--open | --open-command P] [--detach]
//                                                   the Deck: every session in GRILL_HOME, one tab per project folder
//                                                   (server info in GRILL_HOME/deck-server.json, --detach log deck-serve.log)
//   sessions [--all]                                list this project's sessions (newest first; --all adds finished ones)
//   pending  --session DIR                          print every Send past agent.handled (replay on resume)
//   wait     --session DIR [--after N] [--timeout S] block until a Send newer than seq N lands, print it, exit 0
//                                                   (exit 3 on timeout) — for agents without a Monitor tool
//   url      --session DIR | --deck [--timeout S] [--all]    print the running server's url (from server.json);
//                                                   --all also prints the LAN URL when the server exposes one
//   patch    --session DIR [--file P]               apply a JSON patch (stdin, or the file P) to state.json: merge,
//                                                   validate, write atomically, print one short summary line;
//                                                   a question with id "next" gets the next free card number
//                                                   across every tab (the line then lists them as "ids")
//   token    [--rotate]                             print where the saved LAN token lives (never the token);
//                                                   --rotate replaces it (the old phone link stops working)
//   ui       [--controls hidden|shown]              print the page prefs in GRILL_HOME/ui.json; --controls shows or
//                                                   hides Stage, Send and Explore deeper (open pages reload by themselves)
//
// Session and global file inventory: README.md (Files).
import http from "node:http";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import tty from "node:tty";
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { rankCards } from "./answer-first.mjs";

const SELF = fileURLToPath(import.meta.url);
const HERE = path.dirname(SELF);
const HOME = process.env.GRILL_HOME || path.join(os.homedir(), ".grill-with-ui");
// ui.json is global, not per session: the theme and the controls choice must survive a new grill
// on a new port. readUi/writeUi are its only readers and writers; a write merges, so setting one
// key never wipes the other.
//   theme     system|light|dark
//   controls  hidden|shown: Stage, Send and Explore deeper. Hidden by default (answers come by voice).
const THEMES = ["system", "light", "dark"];
const CONTROLS = ["hidden", "shown"];
const uiFile = path.join(HOME, "ui.json");
function readUi() {
  let ui = {};
  try { const v = JSON.parse(fs.readFileSync(uiFile, "utf8")); if (v && typeof v === "object") ui = v; } catch { /* no prefs yet */ }
  return { theme: THEMES.includes(ui.theme) ? ui.theme : "system", controls: CONTROLS.includes(ui.controls) ? ui.controls : "hidden" };
}
function writeUi(change) {
  fs.mkdirSync(HOME, { recursive: true });
  writeJson(uiFile, { ...readUi(), ...change });
}

function parseArgs(argv) {
  const o = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith("--")) { o._.push(a); continue; }
    const k = a.slice(2), v = argv[i + 1];
    if (v === undefined || v.startsWith("--")) o[k] = true; else { o[k] = v; i++; }
  }
  return o;
}
const print = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const die = (msg, code = 2) => { process.stderr.write(`grill: ${msg}\n`); process.exit(code); };
// Atomic: a temp file in the same folder, then rename, so a reader never sees half a file.
function writeJson(file, obj) {
  const text = JSON.stringify(obj, null, 2) + "\n";
  const tmp = `${file}.${process.pid}.tmp`;
  try { fs.writeFileSync(tmp, text); fs.renameSync(tmp, file); } catch (e) { fs.rmSync(tmp, { force: true }); throw e; }
  return Buffer.byteLength(text);
}
function mustSession(o) {
  if (!o.session || o.session === true) die("--session <dir> is required");
  const dir = path.resolve(o.session);
  if (!fs.existsSync(dir)) die(`no such session folder: ${dir}`);
  return dir;
}

// ---- session key: git common root (all worktrees share it), cwd outside git ----
function projectRoot(cwd) {
  try {
    const common = execFileSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"],
      { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
    return fs.realpathSync(path.dirname(common));
  } catch { return fs.realpathSync(cwd); }
}
const keyOf = (root) => root.replace(/^[\\/]+/, "").replace(/[\\/:]+/g, "-");
function stamp(d = new Date()) {
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

function cmdNew(o) {
  const project = projectRoot(process.cwd());
  const key = keyOf(project);
  const dir = path.join(HOME, "sessions", key);
  fs.mkdirSync(dir, { recursive: true });
  const id = stamp();
  let session = path.join(dir, id);
  for (let n = 2; fs.existsSync(session); n++) session = path.join(dir, `${id}-${n}`);
  fs.mkdirSync(session);
  const now = new Date().toISOString();
  writeJson(path.join(session, "state.json"), {
    topic: typeof o.topic === "string" ? o.topic : "",
    intent: typeof o.intent === "string" ? o.intent : "",
    doc: typeof o.doc === "string" ? o.doc : "",
    project, created: now, agent: { status: "working", since: now }, terms: [], questions: [],
  });
  fs.writeFileSync(path.join(session, "events.jsonl"), "");
  print({ session, key, project, id: path.basename(session), doc: typeof o.doc === "string" ? o.doc : "", intent: typeof o.intent === "string" ? o.intent : "" });
}

// ---- events.jsonl helpers ----
function readEvents(file) {
  if (!fs.existsSync(file)) return [];
  const out = [];
  for (const line of fs.readFileSync(file, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try { out.push({ line, ev: JSON.parse(line) }); } catch { /* partial or corrupt line: skip */ }
  }
  return out;
}
const lastSeq = (file) => readEvents(file).reduce((m, { ev }) => Math.max(m, Number(ev.seq) || 0), 0);
function readState(session) {
  try { return JSON.parse(fs.readFileSync(path.join(session, "state.json"), "utf8")); } catch { return null; }
}
const isOpen = (q) => q.status === "open" || q.status === "reopened";
// An info card (its only choice is "Got it") tells him something; it never counts as waiting (7 Dec).
const isInfo = (q) => Array.isArray(q.options) && q.options.length === 1 && isObj(q.options[0])
  && typeof q.options[0].text === "string" && q.options[0].text.trim().replace(/[.!]+$/, "").trim().toLowerCase() === "got it";
const waitsOnHim = (q) => isOpen(q) && !isInfo(q);

// ---- pictures on cards: a question's `image` is a file directly inside its session folder ----
// One rule for the schema (validateState), patch (the file must exist) and GET /image/<name>.
const IMAGE_TYPES = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", svg: "image/svg+xml", mp4: "video/mp4", webm: "video/webm" };
// A card's picture may be a video (The owner, 12 Dec: "preview the videos on the deck"). Videos are streamed
// with Range support: phones (iOS Safari) only play a <video> whose server answers byte ranges.
function sendPicture(req, res, file, headers) {
  const type = IMAGE_TYPES[path.extname(file).slice(1).toLowerCase()];
  const size = fs.statSync(file).size;
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || "");
  let start = 0, end = size - 1, code = 200;
  if (m && (m[1] || m[2])) {
    if (m[1]) { start = Number(m[1]); if (m[2]) end = Math.min(Number(m[2]), size - 1); }
    else { start = Math.max(0, size - Number(m[2])); }
    if (start > end || start >= size) { res.writeHead(416, { "content-range": `bytes */${size}` }); return res.end(); }
    code = 206;
  }
  res.writeHead(code, { "content-type": type, "cache-control": "no-store", "accept-ranges": "bytes", "content-length": end - start + 1,
    ...(code === 206 ? { "content-range": `bytes ${start}-${end}/${size}` } : {}), ...headers });
  if (req.method === "HEAD") return res.end();
  fs.createReadStream(file, { start, end }).pipe(res);
}
const IMAGE_NAME = new RegExp(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\\.(${Object.keys(IMAGE_TYPES).join("|")})$`, "i");
const imageName = (v) => typeof v === "string" && IMAGE_NAME.test(v);
// The name rule already rules out slashes. realpath rules out a symlink that leads outside, and
// the target must pass the name rule too, so a.png -> state.json is not an image.
function imagePath(session, name) {
  if (!imageName(name)) return null;
  try {
    const file = fs.realpathSync(path.join(session, name));
    return path.dirname(file) === fs.realpathSync(session) && imageName(path.basename(file)) && fs.statSync(file).isFile() ? file : null;
  } catch { return null; }
}

// ---- sessions (for resume) ----
function cmdSessions(o) {
  const dir = path.join(HOME, "sessions", keyOf(projectRoot(process.cwd())));
  if (!fs.existsSync(dir)) return;
  const rows = [];
  for (const id of fs.readdirSync(dir)) {
    const session = path.join(dir, id);
    const st = readState(session);
    if (!st) continue;
    const qs = Array.isArray(st.questions) ? st.questions : [];
    rows.push({
      session, id, topic: st.topic || "", intent: st.intent || "", doc: st.doc || "", created: st.created || "", finished: st.finished || null,
      open: qs.filter(isOpen).length, answered: qs.filter((q) => q.status === "answered").length,
      handled: Number(st.agent && st.agent.handled) || 0, lastSeq: lastSeq(path.join(session, "events.jsonl")),
    });
  }
  rows.sort((a, b) => (b.created < a.created ? -1 : b.created > a.created ? 1 : b.id.localeCompare(a.id)));
  for (const r of rows) if (o.all || !r.finished) print(r);
}

// ---- pending (replay on resume) ----
function cmdPending(o) {
  const session = mustSession(o);
  const st = readState(session);
  const handled = Number(st && st.agent && st.agent.handled) || 0;
  for (const { line, ev } of readEvents(path.join(session, "events.jsonl"))) {
    if ((Number(ev.seq) || 0) > handled) process.stdout.write(line + "\n");
  }
}

// ---- deck: every session under GRILL_HOME/sessions, one tab per project folder ----
// `serve --deck` shows all of them. A project is a folder under sessions/ (the project key), so
// every session started in one project folder (any worktree) lands on the same tab. Cards belong
// to the project, not the session: the tab merges every session's questions, finished or not.
// The merged state has the shape the page already reads; each card's id becomes "<id>@<session id>"
// (unique across sessions) and `label` keeps the id the page shows.
const sessionsDir = path.join(HOME, "sessions");
const stateCache = new Map(); // state.json path -> { mtimeMs, size, st }: parse a file again only when it changed
function readStateCached(session) {
  const file = path.join(session, "state.json");
  let stat;
  try { stat = fs.statSync(file); } catch { stateCache.delete(file); return null; }
  const c = stateCache.get(file);
  if (c && c.mtimeMs === stat.mtimeMs && c.size === stat.size) return c.st;
  try {
    const st = JSON.parse(fs.readFileSync(file, "utf8"));
    if (!isObj(st)) return c ? c.st : null;
    stateCache.set(file, { mtimeMs: stat.mtimeMs, size: stat.size, st });
    return st;
  } catch { return c ? c.st : null; } // caught mid-write (a hand edit): keep the last good parse
}
const subdirs = (dir) => { try { return fs.readdirSync(dir, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name); } catch { return []; } };
const createdOf = (s) => (typeof s.st.created === "string" ? s.st.created : "");
// Every project with at least one readable session, newest session first; sessions inside a
// project oldest first.
function deckProjects() {
  const out = [];
  for (const key of subdirs(sessionsDir)) {
    const sessions = [];
    for (const id of subdirs(path.join(sessionsDir, key))) {
      const session = path.join(sessionsDir, key, id);
      const st = readStateCached(session);
      if (st && Array.isArray(st.questions)) sessions.push({ id, session, st });
    }
    if (!sessions.length) continue;
    sessions.sort((a, b) => createdOf(a).localeCompare(createdOf(b)) || a.id.localeCompare(b.id));
    const last = sessions[sessions.length - 1];
    const folder = typeof last.st.project === "string" && last.st.project ? last.st.project : "";
    out.push({ key, folder, name: folder ? path.basename(folder) : key, sessions, newest: createdOf(last) + " " + last.id });
  }
  out.sort((a, b) => b.newest.localeCompare(a.newest) || a.key.localeCompare(b.key));
  // Two folders with the same name (two clones) get their parent folder in front.
  for (const p of out) if (p.folder && out.filter((x) => x.name === p.name).length > 1) p.name = path.basename(path.dirname(p.folder)) + "/" + p.name;
  // Each folder's crew word right next to its name: "blue-harbor (Vega)" (The owner, 5 Dec).
  const crews = readCrews();
  for (const p of out) {
    const crew = p.folder ? crews[path.basename(p.folder).toLowerCase()] : "";
    if (crew) { p.crew = crew; p.name = `${p.name} (${crew})`; }
  }
  return out;
}
// GRILL_HOME/crews.json: { "<folder name, lowercase>": "<crew word>" }, written by whoever names
// the folders (the Discord bot). Read again only when it changes; missing or broken = no words.
const crewsFile = path.join(HOME, "crews.json");
let crewsCache = { key: "", map: {} };
function readCrews() {
  let stat;
  try { stat = fs.statSync(crewsFile); } catch { return {}; }
  const key = `${stat.mtimeMs} ${stat.size}`;
  if (crewsCache.key === key) return crewsCache.map;
  let map = {};
  try {
    const raw = JSON.parse(fs.readFileSync(crewsFile, "utf8"));
    if (isObj(raw)) for (const [k, v] of Object.entries(raw)) if (typeof v === "string" && v.trim()) map[k.toLowerCase()] = v.trim().slice(0, 40);
  } catch { map = {}; }
  crewsCache = { key, map };
  return map;
}
const openCount = (p) => p.sessions.reduce((n, s) => n + s.st.questions.filter((q) => isObj(q) && waitsOnHim(q)).length, 0);
function deckList() {
  return deckProjects().map((p) => ({ key: p.key, name: p.name, ...(p.crew ? { crew: p.crew } : {}), folder: p.folder, sessions: p.sessions.length, open: openCount(p),
    total: p.sessions.reduce((n, s) => n + s.st.questions.filter((q) => isObj(q) && typeof q.id === "string").length, 0) }));
}
// The lead session speaks for the tab (title, intent, note, agent status, listener): the newest
// one not finished, else the newest. The visual is the lead's, else the newest session's that has one.
function deckRoles(p) {
  const newestFirst = p.sessions.slice().reverse();
  const lead = newestFirst.find((s) => !s.st.finished) || newestFirst[0];
  const hasVisual = (s) => isObj(s.st.visual);
  const vis = hasVisual(lead) ? lead : newestFirst.find(hasVisual) || null;
  return { lead, vis, newestFirst };
}
const cardId = (q, s) => `${q.id}@${s.id}`;
function deckState(p) {
  const { lead, vis, newestFirst } = deckRoles(p);
  const L = lead.st;
  const out = {};
  for (const k of ["topic", "intent", "doc", "note"]) if (typeof L[k] === "string") out[k] = L[k];
  out.project = p.folder;
  out.created = `deck:${p.key}`; // the page keeps staged answers per tab under project + created
  if (isObj(L.agent)) out.agent = L.agent;
  // A finished session no longer locks the tab: its open cards stay answerable.
  if (p.sessions.every((s) => s.st.finished)) out.finished = L.finished;
  const canvas = [lead, ...newestFirst].map((s) => s.st.canvas).find(isHttpUrl);
  if (canvas) out.canvas = canvas;
  if (Array.isArray(L.axes)) out.axes = L.axes;
  const leadAxes = JSON.stringify(Array.isArray(L.axes) ? L.axes : DEFAULT_AXES);
  const terms = new Map();
  for (const s of p.sessions) for (const t of Array.isArray(s.st.terms) ? s.st.terms : []) if (isObj(t) && typeof t.term === "string") terms.set(t.term, t);
  out.terms = [...terms.values()];
  if (vis) out.visual = vis.st.visual;
  out.deck = { key: p.key, name: p.name, lead: lead.id, ...(vis ? { visual: vis.id } : {}) };
  out.sessions = p.sessions.map((s, order) => ({ id: s.id, order, topic: typeof s.st.topic === "string" ? s.st.topic : "",
    created: createdOf(s), handled: Number(isObj(s.st.agent) && s.st.agent.handled) || 0, finished: !!s.st.finished }));
  out.questions = p.sessions.flatMap((s, order) => {
    const axes = JSON.stringify(Array.isArray(s.st.axes) ? s.st.axes : DEFAULT_AXES);
    return s.st.questions.filter((q) => isObj(q) && typeof q.id === "string").map((q) => ({
      ...q, id: cardId(q, s), label: q.id, sess: order,
      ...(Array.isArray(q.deps) ? { deps: q.deps.map((d) => `${d}@${s.id}`) } : {}),
      ...(typeof q.image === "string" ? { image: `${s.id}/${q.image}` } : {}),
      ...(axes !== leadAxes ? { axes: JSON.parse(axes) } : {}),
    }));
  });
  return out;
}

// ---- Answer first: one extra tab, first in the row, mixing every project's open cards ranked
// most urgent first (answer-first.mjs decides the order). Its cards are the project tabs' cards with
// the project key added: "<id>@<session id>@<project key>", and its picture "<project key>/<session id>/<file>".
// Answering one there goes to the same session's events.jsonl as answering it on its own tab.
const ANSWER_FIRST = "answer-first";
const afCards = (projects) => projects.flatMap((p) => {
  const st = deckState(p);
  return st.questions.filter(isOpen).map((q) => {
    const { deps, sess, ...card } = q; // deps point at cards that may not be on this tab
    return { ...card, id: `${q.id}@${p.key}`, project: p.key, projectName: p.name, ...(p.crew ? { crew: p.crew } : {}),
      ...(typeof q.image === "string" ? { image: `${p.key}/${q.image}` } : {}),
      ...(!q.axes && Array.isArray(st.axes) ? { axes: st.axes } : {}) };
  });
});
function answerFirstState(projects, now = new Date()) {
  return {
    topic: "Answer first", intent: "Every project's open cards in one list, most urgent first.",
    project: "", created: `deck:${ANSWER_FIRST}`, ranked: true, terms: [],
    deck: { key: ANSWER_FIRST, name: "Answer first" },
    sessions: projects.flatMap((p) => deckState(p).sessions.map((x) => ({ ...x, id: `${x.id}@${p.key}` }))),
    questions: rankCards(afCards(projects), now),
  };
}

// ---- listener: is an agent listening for sends? ----
// The page warns when no agent is listening, because sends then only queue. A sign of life is a
// heartbeat from a running `wait` (listener.json) or a patch (state.json's mtime: only the agent
// writes it). It counts for LISTENER_FRESH_MS: the wait loop re-runs `wait` every few seconds, so
// this spans the gap between one wait and the next, yet a listener that is gone shows within
// half a minute. A `serve` whose output a Monitor reads is itself the listener (see stdoutIsRead).
const LISTENER_FRESH_MS = 30_000;
const HEARTBEAT_MS = 2000;
// Does anything read what this process prints? Under a Monitor stdout is a pipe the harness
// reads. Detached (stdout is serve.log), sent to /dev/null or NUL, or left on a terminal, nobody
// is. If stdout cannot be inspected, assume a pipe: a false "nobody listening" is the worse error.
function stdoutIsRead() {
  if (tty.isatty(1)) return false;
  try { const s = fs.fstatSync(1); return !(s.isFile() || s.isCharacterDevice()); } catch { return true; }
}
function listenerOf(session, selfListening) {
  if (selfListening) return { listening: true, via: "serve", at: new Date().toISOString(), session };
  const signs = [];
  try { const t = Date.parse(JSON.parse(fs.readFileSync(path.join(session, "listener.json"), "utf8")).at); if (Number.isFinite(t)) signs.push({ via: "wait", t }); } catch { /* no wait has run */ }
  try { signs.push({ via: "patch", t: fs.statSync(path.join(session, "state.json")).mtimeMs }); } catch { /* no state */ }
  const last = signs.sort((a, b) => b.t - a.t)[0];
  if (!last) return { listening: false, via: null, at: null, session };
  return { listening: Date.now() - last.t <= LISTENER_FRESH_MS, via: last.via, at: new Date(last.t).toISOString(), session };
}

// ---- LAN token: one saved secret, so the phone link survives restarts ----
// The only code that touches lan-token. A file that is not a token stops serve rather than being
// replaced: a silent new token would break the link saved on the phone.
const tokenFile = path.join(HOME, "lan-token");
const TOKEN_RE = /^[0-9a-f]{32}$/;
function loadLanToken({ rotate = false } = {}) {
  fs.mkdirSync(HOME, { recursive: true });
  const fresh = crypto.randomBytes(16).toString("hex");
  // Written whole to a temp file first, so no reader ever sees an empty or half-written token.
  const tmp = `${tokenFile}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, fresh + "\n", { mode: 0o600 });
  try {
    if (rotate) { fs.renameSync(tmp, tokenFile); return fresh; }
    fs.linkSync(tmp, tokenFile); // fails with EEXIST if a token is already saved: never overwrite it
    return fresh;
  } catch (e) {
    if (e.code !== "EEXIST") throw e; // saved earlier, or by a serve starting alongside
  } finally { fs.rmSync(tmp, { force: true }); }
  fs.chmodSync(tokenFile, 0o600);
  const saved = fs.readFileSync(tokenFile, "utf8").trim();
  if (!TOKEN_RE.test(saved)) die(`${tokenFile} is not a valid token; run \`server.mjs token --rotate\` to make a new one (the old phone link stops working)`);
  return saved;
}
// Prints where the token lives, never the token: the link itself is in server.json (`url --all`).
function cmdToken(o) {
  if (o.rotate) loadLanToken({ rotate: true });
  print({ file: tokenFile, rotated: !!o.rotate, ...(o.rotate ? { note: "restart the server to use the new token" } : {}) });
}

// ---- ui: the global page prefs that have no button on the page ----
function cmdUi(o) {
  if (o.controls !== undefined) {
    if (!CONTROLS.includes(o.controls)) die(`--controls must be ${CONTROLS.join(" or ")}`);
    writeUi({ controls: o.controls });
  }
  print(readUi());
}

// ---- serve ----
// A printed URL is a promise the server keeps: the LAN URL is printed only
// when the server actually listens beyond loopback (--lan or an --host that
// binds all interfaces). The default stays loopback-only.
function lanIPv4All() {
  const out = [];
  for (const addrs of Object.values(os.networkInterfaces())) {
    for (const a of addrs || []) {
      if (a && a.family === "IPv4" && !a.internal) out.push(a.address);
    }
  }
  return out;
}
// Prefer the Wi-Fi-style private ranges over VPN/carrier addresses: on a machine
// with Tailscale the first non-internal IPv4 can be 100.x, not the LAN one.
function isRFC1918(ip) {
  if (ip.startsWith("10.")) return true;
  if (ip.startsWith("192.168.")) return true;
  const m = ip.match(/^172\.(\d+)\./);
  if (m) { const n = Number(m[1]); return n >= 16 && n <= 31; }
  return false;
}
function lanIPv4() {
  const all = lanIPv4All();
  return all.find(isRFC1918) || all[0] || null;
}
// Loopback in the forms Node reports it: 127.0.0.1, ::1, and IPv4-mapped ::ffff:127.0.0.1.
function isLoopbackAddr(addr) {
  if (!addr) return true;
  if (addr === "::1") return true;
  const v4 = addr.startsWith("::ffff:") ? addr.slice(7) : addr;
  return v4 === "127.0.0.1";
}
function isLoopbackHost(h) {
  return h === "127.0.0.1" || h === "localhost" || h === "::1" || h === "::ffff:127.0.0.1";
}
function defaultOpener(url) {
  if (process.platform === "darwin") return ["open", url];
  if (process.platform === "win32") return ["cmd", "/c", "start", "", url];
  if (process.platform === "linux" || process.platform === "freebsd" || process.platform === "openbsd") return ["xdg-open", url];
  return null;
}
// Best effort by contract: diagnostics go to stderr, stdout keeps the
// ready-plus-sends protocol untouched, and a failed launch never fails setup.
// Exactly one stderr line, once the outcome is known: a missing opener (ENOENT)
// and one that exits non-zero (xdg-open on a headless box) both say "open it by
// hand" — the URL the agent prints is then the way in.
function openPage(url, command) {
  const argv = command ? [command, url] : defaultOpener(url);
  if (!argv) { process.stderr.write(`grill: no browser opener on this platform; open ${url} by hand\n`); return; }
  let reported = false;
  const report = (ok) => {
    if (reported) return;
    reported = true;
    process.stderr.write(ok ? `grill: opened ${url} in the browser\n` : `grill: could not open ${url} automatically; open it by hand\n`);
  };
  let child;
  try {
    child = spawn(argv[0], argv.slice(1), { detached: true, stdio: "ignore" });
  } catch {
    report(false);
    return;
  }
  child.on("error", () => report(false));
  child.on("exit", (code) => report(code === 0));
  child.unref();
}
function cmdServe(o) {
  // --deck: every session in GRILL_HOME, one tab per project folder (see deckProjects). Without it,
  // one session, exactly as before.
  const deck = !!o.deck;
  if (deck && o.session !== undefined) die("use --deck or --session <dir>, not both");
  const session = deck ? null : mustSession(o);
  if (deck) fs.mkdirSync(HOME, { recursive: true });
  const baseDir = deck ? HOME : session;
  const explicitHost = o.host !== undefined ? (o.host !== true ? String(o.host) : "") : null;
  if (o.lan && explicitHost !== null) die("use --lan or --host <addr>, not both");
  const openCommand = o["open-command"] !== undefined && o["open-command"] !== true ? String(o["open-command"]) : null;
  if (o["open-command"] === true) die("--open-command needs a program path");
  if (o.open && openCommand) die("use --open or --open-command <program>, not both");
  let host = "127.0.0.1";
  let needLanUrl = false;
  if (o.lan) {
    if (!lanIPv4()) die("--lan needs a LAN IPv4 interface and none was found");
    host = "0.0.0.0";
    needLanUrl = true;
  } else if (explicitHost !== null) {
    if (!explicitHost) die("--host needs an address");
    host = explicitHost;
  }
  // Flags are checked here, before detaching, so a bad combination fails in the foreground. The
  // detached child gets every other flag (--lan, --host, --open ...) and does the opening itself,
  // once it listens.
  if (o.detach) return serveDetached(baseDir, deck);
  const anyInterface = host === "0.0.0.0" || host === "::";
  // LAN exposure needs a secret: 128 bits saved once in GRILL_HOME (see loadLanToken), so the
  // printed LAN URL (?t=...) stays the same across restarts. It is required on every request
  // whose socket is not loopback. Loopback keeps today's behavior untouched.
  const exposed = needLanUrl || anyInterface || !isLoopbackHost(host);
  const lanToken = exposed ? loadLanToken() : null;
  const tokenOk = (got) => {
    if (!lanToken || typeof got !== "string" || !got) return false;
    const a = Buffer.from(got), b = Buffer.from(lanToken);
    return a.length === b.length && crypto.timingSafeEqual(a, b);
  };
  const events = deck ? null : path.join(session, "events.jsonl");
  const stateFile = deck ? null : path.join(session, "state.json");
  const serverFile = path.join(baseDir, deck ? "deck-server.json" : "server.json");
  // A deck serves many sessions, so its own output never stands for one agent listening.
  const selfListening = !deck && stdoutIsRead();
  const page = path.join(HERE, "page.html");
  let seq = deck ? 0 : lastSeq(events);
  // Sends another process appends (the Deck, answering this session's cards) are printed here too,
  // so an agent whose Monitor reads this server wakes for them as for its own page's sends.
  let echoed = seq, eventsSize = -1;
  const echoNew = () => {
    let size; try { size = fs.statSync(events).size; } catch { return; }
    if (size === eventsSize) return;
    eventsSize = size;
    for (const { line, ev } of readEvents(events)) {
      const n = Number(ev.seq) || 0;
      if (n > echoed) { echoed = n; seq = Math.max(seq, n); process.stdout.write(line + "\n"); }
    }
  };
  if (!deck) setInterval(echoNew, 1000).unref();
  let lastGoodState = null;
  let selfHosts = [];
  let selfOrigins = [];

  const send = (res, code, body, type, headers = {}) => { res.writeHead(code, { "content-type": type, "cache-control": "no-store", ...headers }); res.end(body); };
  const json = (res, code, obj, headers) => send(res, code, JSON.stringify(obj), "application/json", headers);
  // A Send is a few KB even with long thread messages; 1 MB is generous and keeps a runaway
  // or hostile client from growing this process without bound. Rejects with TOO_LARGE.
  const MAX_BODY = 1024 * 1024;
  const TOO_LARGE = Symbol("too large");
  const readBody = (req) => new Promise((resolve, reject) => {
    if (Number(req.headers["content-length"]) > MAX_BODY) return reject(TOO_LARGE);
    const chunks = []; let n = 0;
    req.on("data", (c) => {
      n += c.length;
      if (n > MAX_BODY) { req.removeAllListeners("data"); reject(TOO_LARGE); return; }
      chunks.push(c);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
  // Closing the socket while the client is still writing makes the kernel reset the connection
  // and the client never sees the 413. So the rest is read and dropped (never kept), and a
  // client still sending 2 s later is cut off.
  const tooLarge = (req, res) => {
    req.resume();
    setTimeout(() => { if (!req.complete) req.socket.destroy(); }, 2000).unref();
    json(res, 413, { error: "request body too large (limit 1 MB)" });
  };
  // DNS rebinding: a web page whose hostname the attacker re-points at 127.0.0.1 becomes
  // "same-origin" with this server in the browser's eyes and could read /state, /events and
  // /visual. Its requests still carry the attacker's hostname in Host, so answer only requests
  // addressed to this server's own loopback names. A mode that listens beyond loopback adds
  // its own host:port to selfHosts (and so to selfOrigins). In LAN mode a non-loopback socket
  // that presents a valid token may use any Host (the page opened as http://<name>.local:<port>/?t=…):
  // the token is the authentication there, and a rebinding page cannot know it. A loopback
  // socket gets no such pass: a foreign Host on loopback is refused whatever the query says.
  const hostAllowed = (req, u) => selfHosts.includes(String(req.headers.host || "").toLowerCase())
    || (!!lanToken && !isLoopbackAddr(req.socket.remoteAddress) && tokenOk(u.searchParams.get("t")));
  // Browsers set Origin on every POST, same-origin or not; reject a mismatch so another tab (or
  // the sandboxed visual iframe, whose Origin is "null") can't forge a request. No Origin at all —
  // curl, wait mode, this project's own tests — is still allowed. http://localhost:<port> is this
  // same server, so that spelling passes too. In LAN mode a valid token is the authentication, so
  // it skips the allowlist (the page may be opened as http://<name>.local:<port>/?t=…), except for
  // the opaque "null" origin: the visual iframe's src carries the token too.
  const originOk = (req, u) => {
    const o = req.headers.origin;
    if (o === undefined || selfOrigins.includes(o)) return true;
    return o !== "null" && tokenOk(u.searchParams.get("t"));
  };

  const srv = http.createServer(async (req, res) => {
    const u = new URL(req.url, "http://x");
    const { pathname } = u;
    if (!hostAllowed(req, u)) return json(res, 403, { error: "unrecognized Host header" });
    // Without the token a LAN neighbor could curl a send into the agent's
    // monitor (no-Origin requests are allowed on loopback, where only local
    // processes can reach the port). Gate every non-loopback socket, all paths.
    if (lanToken && !isLoopbackAddr(req.socket.remoteAddress)) {
      if (!tokenOk(u.searchParams.get("t"))) return json(res, 403, { error: "missing or invalid LAN token" });
    }
    if (req.method === "GET" && pathname === "/") {
      const ui = readUi();
      const html = fs.readFileSync(page, "utf8").replace("__GRILL_THEME__", ui.theme).replace("__GRILL_CONTROLS__", ui.controls)
        .replace("__GRILL_DECK__", deck ? "tabs" : "");
      return send(res, 200, html, "text/html; charset=utf-8");
    }
    if (deck) return deckRoute(req, res, u);
    if (req.method === "GET" && pathname === "/state") {
      // `patch` swaps state.json in atomically, but a hand-written file can be caught mid-write:
      // then serve the last parse that worked.
      try { const raw = fs.readFileSync(stateFile, "utf8"); JSON.parse(raw); lastGoodState = raw; } catch { /* keep lastGoodState */ }
      if (lastGoodState === null) return json(res, 404, { error: "no state" });
      return send(res, 200, lastGoodState, "application/json");
    }
    if (req.method === "GET" && pathname === "/listener") return json(res, 200, listenerOf(session, selfListening));
    if (req.method === "GET" && pathname === "/events") return send(res, 200, fs.existsSync(events) ? fs.readFileSync(events) : "", "application/x-ndjson");
    if (req.method === "GET" && pathname === "/visual") {
      const visual = path.join(session, "visual.html"); // written only by the agent; shown by the page in a sandboxed iframe
      if (!fs.existsSync(visual)) return json(res, 404, { error: "no visual" });
      // The iframe's sandbox attribute only applies inside the page; this header sandboxes the
      // visual wherever it is opened (a new tab, a bookmark), so its scripts never get this
      // server's origin and with it /state, /events or a same-origin /send.
      return send(res, 200, fs.readFileSync(visual), "text/html; charset=utf-8", { "content-security-policy": "sandbox allow-scripts" });
    }
    if (req.method === "GET" && pathname.startsWith("/image/")) {
      let name = null;
      try { name = decodeURIComponent(pathname.slice("/image/".length)); } catch { /* bad escape: not found */ }
      const file = imagePath(session, name);
      if (!file) return json(res, 404, { error: "no such image" });
      // nosniff + sandbox CSP: an SVG opened on its own (a new tab) cannot run script or reach /state.
      return sendPicture(req, res, file, {
        "x-content-type-options": "nosniff", "content-security-policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
      });
    }
    if (req.method === "POST" && pathname === "/send") {
      if (!originOk(req, u)) return json(res, 403, { error: "cross-origin request rejected" });
      let parsed;
      try { parsed = JSON.parse(await readBody(req)); } catch (e) { return e === TOO_LARGE ? tooLarge(req, res) : json(res, 400, { error: "body must be JSON" }); }
      if (!parsed || !Array.isArray(parsed.actions) || parsed.actions.length === 0) return json(res, 400, { error: "actions must be a non-empty array" });
      // The file, not only this process, decides the next number: a Deck (serve --deck) may have
      // appended sends for this session too.
      echoNew(); // first print any Deck send not printed yet, so marking this one printed never skips it
      seq = Math.max(seq, lastSeq(events)) + 1;
      const line = JSON.stringify({ type: "send", seq, at: new Date().toISOString(), session, actions: parsed.actions });
      fs.appendFileSync(events, line + "\n");
      echoed = seq;
      process.stdout.write(line + "\n"); // this is what wakes the agent
      return json(res, 200, { ok: true, seq });
    }
    if (req.method === "POST" && pathname === "/theme") {
      if (!originOk(req, u)) return json(res, 403, { error: "cross-origin request rejected" });
      let t;
      try { t = JSON.parse(await readBody(req)).theme; } catch (e) { if (e === TOO_LARGE) return tooLarge(req, res); }
      if (!THEMES.includes(t)) return json(res, 400, { error: "theme must be system, light or dark" });
      writeUi({ theme: t });
      return json(res, 200, { ok: true });
    }
    json(res, 404, { error: "not found" });
  });
  // ---- deck routes: the same paths, for the tab named by ?p=<project key> ----
  // /state without p answers for the first tab (an old bookmark still shows cards); an unknown p
  // is 404, so a tab never shows another project's cards.
  async function deckRoute(req, res, u) {
    const { pathname } = u;
    const projects = deckProjects();
    if (req.method === "GET" && pathname === "/projects") {
      const list = deckList();
      const answerFirst = list.length ? { key: ANSWER_FIRST, name: "Answer first", open: list.reduce((n, x) => n + x.open, 0) } : null;
      return json(res, 200, { home: HOME, projects: list, ...(answerFirst ? { answerFirst } : {}) });
    }
    const want = u.searchParams.get("p");
    // A write must name its tab: a send without p never lands on whichever project is newest.
    if (req.method === "POST" && pathname === "/send" && !want) return json(res, 400, { error: "p (the tab's project key) is required" });
    if (want === ANSWER_FIRST) return answerFirstRoute(req, res, u, projects);
    const p = want ? projects.find((x) => x.key === want) : projects[0];
    const stateless = req.method === "POST" && pathname === "/theme";
    if (!p && !stateless) return json(res, 404, { error: want ? "no such project" : "no state" });
    if (req.method === "GET" && pathname === "/state") return send(res, 200, JSON.stringify(deckState(p)), "application/json");
    if (req.method === "GET" && pathname === "/listener") return json(res, 200, listenerOf(deckRoles(p).lead.session, selfListening));
    if (req.method === "GET" && pathname === "/events") {
      const file = path.join(deckRoles(p).lead.session, "events.jsonl");
      return send(res, 200, fs.existsSync(file) ? fs.readFileSync(file) : "", "application/x-ndjson");
    }
    if (req.method === "GET" && pathname === "/visual") {
      const { vis } = deckRoles(p);
      const visual = vis && path.join(vis.session, "visual.html");
      if (!visual || !fs.existsSync(visual)) return json(res, 404, { error: "no visual" });
      return send(res, 200, fs.readFileSync(visual), "text/html; charset=utf-8", { "content-security-policy": "sandbox allow-scripts" });
    }
    if (req.method === "GET" && pathname.startsWith("/image/")) {
      // The merged card's image is "<session id>/<file>"; the page sends it as one escaped segment.
      let name = null;
      try { name = decodeURIComponent(pathname.slice("/image/".length)); } catch { /* bad escape: not found */ }
      return sendDeckImage(req, res, p, name);
    }
    if (req.method === "POST" && pathname === "/send") {
      if (!originOk(req, u)) return json(res, 403, { error: "cross-origin request rejected" });
      let parsed;
      try { parsed = JSON.parse(await readBody(req)); } catch (e) { return e === TOO_LARGE ? tooLarge(req, res) : json(res, 400, { error: "body must be JSON" }); }
      if (!parsed || !Array.isArray(parsed.actions) || parsed.actions.length === 0) return json(res, 400, { error: "actions must be a non-empty array" });
      const bySession = new Map();
      const err = routeActions(p, parsed.actions, bySession);
      if (err) return json(res, 400, { error: err });
      const seqs = appendSends(bySession, (s) => s.id);
      return json(res, 200, { ok: true, seq: Math.max(...Object.values(seqs)), seqs });
    }
    if (stateless) {
      if (!originOk(req, u)) return json(res, 403, { error: "cross-origin request rejected" });
      let t;
      try { t = JSON.parse(await readBody(req)).theme; } catch (e) { if (e === TOO_LARGE) return tooLarge(req, res); }
      if (!THEMES.includes(t)) return json(res, 400, { error: "theme must be system, light or dark" });
      writeUi({ theme: t });
      return json(res, 200, { ok: true });
    }
    json(res, 404, { error: "not found" });
  }
  // Each action goes to the session that owns its card, with the card's own id; one without
  // a card (visualize, visual feedback, finish) goes to the session that owns the visual, else the lead.
  // Fills bySession (session -> actions); returns an error line instead when a card is not on this tab.
  function routeActions(p, list, bySession) {
    const { lead, vis } = deckRoles(p);
    for (const a of list) {
      let s = null, action = a;
      if (isObj(a) && typeof a.q === "string") {
        const at = a.q.lastIndexOf("@");
        s = at > 0 ? p.sessions.find((x) => x.id === a.q.slice(at + 1)) : null;
        if (!s) return `no card ${a.q} on this tab`;
        action = { ...a, q: a.q.slice(0, at) };
      } else s = isObj(a) && (a.type === "visualize" || a.type === "visual-feedback") && vis ? vis : lead;
      if (!bySession.has(s)) bySession.set(s, []);
      bySession.get(s).push(action);
    }
    return null;
  }
  function appendSends(bySession, keyOf) {
    const seqs = {};
    for (const [s, actions] of bySession) {
      const file = path.join(s.session, "events.jsonl");
      const n = lastSeq(file) + 1;
      const line = JSON.stringify({ type: "send", seq: n, at: new Date().toISOString(), session: s.session, actions });
      fs.appendFileSync(file, line + "\n");
      process.stdout.write(line + "\n");
      seqs[keyOf(s)] = n;
    }
    return seqs;
  }
  // name is "<session id>/<file>" on the project's tab.
  function sendDeckImage(req, res, p, name) {
    const cut = typeof name === "string" ? name.indexOf("/") : -1;
    const s = p && cut > 0 ? p.sessions.find((x) => x.id === name.slice(0, cut)) : null;
    const file = s ? imagePath(s.session, name.slice(cut + 1)) : null;
    if (!file) return json(res, 404, { error: "no such image" });
    return sendPicture(req, res, file, {
      "x-content-type-options": "nosniff", "content-security-policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
    });
  }
  // The Answer first tab (?p=answer-first): read-only paths answer for the mix; a send takes card
  // answers only and hands each to its own project tab's session, exactly as that tab would.
  async function answerFirstRoute(req, res, u, projects) {
    const { pathname } = u;
    if (req.method === "GET" && pathname === "/state") return send(res, 200, JSON.stringify(answerFirstState(projects)), "application/json");
    if (req.method === "GET" && pathname === "/listener") return json(res, 200, { listening: null, via: "mixed", at: null }); // many agents: never warn on a guess
    if (req.method === "GET" && pathname === "/events") return send(res, 200, "", "application/x-ndjson");
    if (req.method === "GET" && pathname === "/visual") return json(res, 404, { error: "no visual" });
    if (req.method === "GET" && pathname.startsWith("/image/")) {
      let name = null;
      try { name = decodeURIComponent(pathname.slice("/image/".length)); } catch { /* bad escape: not found */ }
      const cut = typeof name === "string" ? name.indexOf("/") : -1;
      return sendDeckImage(req, res, cut > 0 ? projects.find((x) => x.key === name.slice(0, cut)) : null, cut > 0 ? name.slice(cut + 1) : null);
    }
    if (req.method === "POST" && pathname === "/send") {
      if (!originOk(req, u)) return json(res, 403, { error: "cross-origin request rejected" });
      let parsed;
      try { parsed = JSON.parse(await readBody(req)); } catch (e) { return e === TOO_LARGE ? tooLarge(req, res) : json(res, 400, { error: "body must be JSON" }); }
      if (!parsed || !Array.isArray(parsed.actions) || parsed.actions.length === 0) return json(res, 400, { error: "actions must be a non-empty array" });
      const bySession = new Map(), keyOf = new Map();
      for (const a of parsed.actions) {
        const at = isObj(a) && typeof a.q === "string" ? a.q.lastIndexOf("@") : -1;
        const p = at > 0 ? projects.find((x) => x.key === a.q.slice(at + 1)) : null;
        if (!p) return json(res, 400, { error: isObj(a) && typeof a.q === "string" ? `no card ${a.q} on this tab` : "this tab only takes card answers" });
        const err = routeActions(p, [{ ...a, q: a.q.slice(0, at) }], bySession);
        if (err) return json(res, 400, { error: err.replace(" on this tab", `@${p.key} on this tab`) });
        for (const s of bySession.keys()) if (!keyOf.has(s)) keyOf.set(s, `${s.id}@${p.key}`);
      }
      const seqs = appendSends(bySession, (s) => keyOf.get(s));
      return json(res, 200, { ok: true, seq: Math.max(...Object.values(seqs)), seqs });
    }
    if (req.method === "POST" && pathname === "/theme") { const v = new URL(u); v.searchParams.delete("p"); return deckRoute(req, res, v); }
    return json(res, 404, { error: "not found" });
  }
  // Port choice: an explicit --port wins; otherwise retry last time's port (so an open tab
  // just resumes polling after a restart) and fall back to ephemeral if it is taken.
  const explicit = o.port !== undefined && o.port !== true;
  let attempt = explicit ? Number(o.port) : rememberedPort(serverFile);
  srv.on("error", (e) => {
    if (!srv.listening && !explicit && attempt !== 0 && e.code === "EADDRINUSE") { attempt = 0; srv.listen(0, host); return; }
    die(`server error: ${e.message}`, 1);
  });
  srv.on("listening", () => {
    const { port } = srv.address();
    const display = anyInterface ? "127.0.0.1" : host;
    let url = `http://${display}:${port}/`;
    let lanUrl = null;
    if (lanToken && (needLanUrl || anyInterface)) {
      const lan = lanIPv4();
      if (lan) lanUrl = `http://${lan}:${port}/?t=${lanToken}`;
    } else if (lanToken) {
      // Explicit --host with a non-loopback address: the primary URL is the LAN URL.
      url = `http://${display}:${port}/?t=${lanToken}`;
    }
    // Every URL printed above names a host this server answers to.
    selfHosts = ["127.0.0.1", "localhost", "[::1]"].map((h) => `${h}:${port}`);
    if (lanUrl) selfHosts.push(new URL(lanUrl).host);
    if (!anyInterface && display !== "127.0.0.1" && display !== "localhost") {
      const h = display.toLowerCase();
      selfHosts.push(`${h.includes(":") && !h.startsWith("[") ? `[${h}]` : h}:${port}`);
    }
    selfOrigins = selfHosts.map((h) => `http://${h}`);
    writeJson(serverFile, { url, port, pid: process.pid, started: new Date().toISOString(), host, ...(lanUrl ? { lanUrl } : {}) });
    print({ type: "ready", url, ...(deck ? { deck: HOME } : { session }), ...(lanUrl ? { lanUrl } : {}) });
    if (o.open || openCommand) openPage(url, openCommand);
  });
  srv.listen(attempt, host);
  // server.json stays on exit on purpose: it remembers the port for the next serve, and
  // `url` checks the pid before trusting it.
  const bye = () => process.exit(0);
  process.on("SIGINT", bye); process.on("SIGTERM", bye); process.on("SIGHUP", bye);
}

// ---- serve --detach (wait mode, every OS) ----
// A server started as a harness background task, or with a shell `&` that keeps the harness's
// pipes open, can hold the agent's turn so `wait` never runs (issue #33). Instead this process
// starts the same server as a detached child with its output in serve.log and no inherited pipes,
// waits until it is listening, prints its ready line, and exits.
// deck: the folder is GRILL_HOME and the files are deck-server.json and deck-serve.log.
const serverFileOf = (dir, deck) => path.join(dir, deck ? "deck-server.json" : "server.json");
async function runningServer(session, deck = false) {
  let info;
  try { info = JSON.parse(fs.readFileSync(serverFileOf(session, deck), "utf8")); } catch { return null; }
  if (!info || !info.url || !info.pid || !alive(info.pid)) return null;
  try { // the pid may have been reused: trust it only if the server at that url answers for this session
    const probe = new URL(info.url); probe.pathname = deck ? "/projects" : "/listener"; // keeps a --host URL's ?t= token
    const r = await fetch(probe, { signal: AbortSignal.timeout(2000) });
    const j = r.ok ? await r.json() : {};
    return (deck ? j.home === session : j.session === session) ? info : null;
  } catch { return null; }
}
async function serveDetached(session, deck = false) {
  const serverFile = serverFileOf(session, deck);
  const log = path.join(session, deck ? "deck-serve.log" : "serve.log");
  const where = deck ? { deck: session } : { session };
  const running = await runningServer(session, deck);
  if (running) return print({ type: "ready", url: running.url, ...where, ...(running.lanUrl ? { lanUrl: running.lanUrl } : {}), pid: running.pid, log, already: true });
  const out = fs.openSync(log, "w");
  // windowsHide: no console window on Windows. detached: its own process group (POSIX: a new
  // session, so a closing terminal's SIGHUP does not reach it).
  const child = spawn(process.execPath, [SELF, ...process.argv.slice(2).filter((a) => a !== "--detach")],
    { detached: true, stdio: ["ignore", out, out], windowsHide: true });
  fs.closeSync(out);
  let exited = null;
  child.on("exit", (code, signal) => { exited = signal || `exit ${code}`; });
  child.on("error", (e) => { exited = e.message; });
  const lastLogLine = () => {
    try { return (fs.readFileSync(log, "utf8").trim().split("\n").pop() || "").replace(/^grill: /, ""); } catch { return ""; }
  };
  const fail = (why) => { const last = oneLine(lastLogLine()); die(`serve --detach: ${why}${last ? `: ${last}` : ""}; see ${log}`, 1); };
  const deadline = Date.now() + 10_000;
  for (;;) {
    let info = null;
    try { info = JSON.parse(fs.readFileSync(serverFile, "utf8")); } catch { /* not written yet */ }
    if (info && info.pid === child.pid && info.url) {
      child.unref();
      return print({ type: "ready", url: info.url, ...where, ...(info.lanUrl ? { lanUrl: info.lanUrl } : {}), pid: child.pid, log });
    }
    if (exited) return fail(`the server stopped before it was ready (${exited})`);
    if (Date.now() > deadline) { try { process.kill(child.pid); } catch { /* already gone */ } return fail("the server did not start within 10s"); }
    await sleep(50);
  }
}

// ---- wait (blocking, for agents without a Monitor tool) ----
function cmdWait(o) {
  const session = mustSession(o);
  const events = path.join(session, "events.jsonl");
  // No --after: everything already on disk counts as seen, snapshotted here at startup. A send
  // that lands while this process is still booting is therefore waited past rather than
  // returned, which is why wait mode passes --after <agent.handled> explicitly.
  const after = o.after !== undefined && o.after !== true ? Number(o.after) : lastSeq(events);
  const deadline = Date.now() + Number(o.timeout !== undefined && o.timeout !== true ? o.timeout : 480) * 1000;
  // The heartbeat tells the page an agent is listening (see listenerOf). A failed write only
  // costs one beat, so it never stops the wait.
  const listenerFile = path.join(session, "listener.json");
  let beat = 0;
  const tick = () => {
    if (Date.now() - beat >= HEARTBEAT_MS) {
      beat = Date.now();
      try { writeJson(listenerFile, { via: "wait", pid: process.pid, at: new Date().toISOString() }); } catch { /* next beat */ }
    }
    for (const { line, ev } of readEvents(events)) {
      if ((Number(ev.seq) || 0) > after) { process.stdout.write(line + "\n"); process.exit(0); }
    }
    if (Date.now() >= deadline) process.exit(3);
    setTimeout(tick, 250);
  };
  tick();
}

function rememberedPort(serverFile) {
  try { const p = Number(JSON.parse(fs.readFileSync(serverFile, "utf8")).port); return Number.isInteger(p) && p > 0 ? p : 0; } catch { return 0; }
}

// ---- url ----
function alive(pid) { try { process.kill(pid, 0); return true; } catch { return false; } }
function cmdUrl(o) {
  const session = o.deck ? HOME : mustSession(o);
  const serverFile = serverFileOf(session, !!o.deck);
  const deadline = Date.now() + Number(o.timeout !== undefined && o.timeout !== true ? o.timeout : 5) * 1000;
  const tick = () => {
    try {
      const info = JSON.parse(fs.readFileSync(serverFile, "utf8"));
      if (info.url && (!info.pid || alive(info.pid))) {
        process.stdout.write(info.url + "\n");
        if (o.all && info.lanUrl) process.stdout.write(info.lanUrl + "\n");
        process.exit(0);
      }
    } catch { /* not there yet */ }
    if (Date.now() >= deadline) die(`no running server for ${session}`, 1);
    setTimeout(tick, 100);
  };
  tick();
}

// ---- patch (the agent's only way to write state.json) ----
// The agent sends only what changed, so the whole state never passes through its context.
//   null deletes a key, at any level
//   agent, visual: merge one level (visual.thread and visual.queued append)
//   questions: keyed by id. A known id merges one level (its thread appends). An unknown id
//     with a title is a new question, appended with defaults; without a title it is an error.
//     A full new card (title, round and rec) on a known id with another title is refused, so a
//     clashing number never merges into an old card. Id "next" takes a free number (cmdPatch).
//   terms: keyed by term; a known term is replaced whole, a new one appended
//   any other key: replaced whole
// Before the merge, the server stamps the times the agent leaves out (see stampTimes).
class PatchError extends Error {}
const bad = (msg) => { throw new PatchError(msg); };
const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const oneLine = (s) => String(s).replace(/\s+/g, " ").trim();
const fieldsOf = (p, where) => {
  if (Object.hasOwn(p, "__proto__")) bad(`"__proto__" in ${where} is not a state.json field`);
  return Object.entries(p);
};
// A value written whole carries no null-valued keys: null means "delete" everywhere.
const clean = (v) => (Array.isArray(v) ? v.map(clean)
  : isObj(v) ? Object.fromEntries(Object.entries(v).filter(([, x]) => x !== null).map(([k, x]) => [k, clean(x)])) : v);
const newQuestionDefaults = () => ({ status: "open", deps: [], options: [], thread: [], durable: false, updated: false });
const THREAD = ["thread"];
const VISUAL_APPENDS = ["thread", "queued"];

// Agents do not reliably know the current time, so the server stamps every time the patch
// leaves out (or gives as null); an explicit time in the patch always wins:
//   agent.since          when the patch gives agent.status
//   <q>.explore.at       when the patch gives a question's explore
//   visual.at            when the patch changes visual.version
//   visual.drawing.since when the patch gives visual.drawing
//   finished.at          when the patch gives finished
//   at on each appended message in a question's thread or visual.thread
// Returns a stamped copy of the patch; shapes it does not recognise are left for the merge
// and validation to reject.
function stampTimes(p, state, now) {
  const fill = (o, k) => (isObj(o) && o[k] == null ? { ...o, [k]: now } : o);
  const messages = (list) => (Array.isArray(list) ? list.map((m) => fill(m, "at")) : list);
  const out = { ...p };
  if (isObj(out.agent) && out.agent.status != null) out.agent = fill(out.agent, "since");
  if (isObj(out.finished)) out.finished = fill(out.finished, "at");
  if (Array.isArray(out.questions)) {
    out.questions = out.questions.map((q) => {
      if (!isObj(q)) return q;
      const s = { ...q };
      if (isObj(s.explore)) s.explore = fill(s.explore, "at");
      if ("thread" in s) s.thread = messages(s.thread);
      return s;
    });
  }
  if (isObj(out.visual)) {
    let v = { ...out.visual };
    const current = isObj(state) && isObj(state.visual) ? state.visual.version : undefined;
    if (v.version != null && v.version !== current) v = fill(v, "at");
    if (isObj(v.drawing)) v.drawing = fill(v.drawing, "since");
    if ("thread" in v) v.thread = messages(v.thread);
    out.visual = v;
  }
  return out;
}

function appendTo(current, added, where) {
  if (!Array.isArray(added)) bad(`${where} in a patch must be an array of the new entries to append`);
  if (current !== undefined && !Array.isArray(current)) bad(`${where} in state.json is not an array`);
  return [...(current || []), ...added.map(clean)];
}
// One level: each key given replaces that key (null deletes it); keys in `appends` append.
function mergeOne(current, p, where, appends = []) {
  if (!isObj(p)) bad(`${where} in a patch must be an object`);
  const out = isObj(current) ? { ...current } : {};
  for (const [k, v] of fieldsOf(p, where)) {
    if (v === null) delete out[k];
    else if (appends.includes(k)) out[k] = appendTo(out[k], v, `${where}.${k}`);
    else out[k] = clean(v);
  }
  return out;
}
function patchQuestions(current, list) {
  if (!Array.isArray(list)) bad("questions in a patch must be an array of entries, each with an id");
  if (!Array.isArray(current)) bad("questions in state.json is not an array");
  const qs = current.slice();
  for (const p of list) {
    if (!isObj(p) || typeof p.id !== "string" || !p.id) bad("every question entry in a patch needs a string id");
    const i = qs.findIndex((q) => isObj(q) && q.id === p.id);
    if (i >= 0) {
      const asNew = p.title != null && p.round != null && p.rec != null;
      if (asNew && p.title !== qs[i].title) bad(`card ${p.id} already exists with another title (${JSON.stringify(oneLine(qs[i].title))}), so the new card was not added; give it id "next" for a free number`);
      qs[i] = mergeOne(qs[i], p, p.id, THREAD); continue;
    }
    if (p.title == null) {
      const ids = qs.map((q) => q && q.id).join(", ") || "none yet";
      bad(`no question ${JSON.stringify(p.id)} in state.json (ids: ${ids}); a new question needs round, title, and rec`);
    }
    const missing = ["round", "rec"].filter((k) => p[k] == null);
    if (missing.length) bad(`new question ${p.id} needs ${missing.join(" and ")}`);
    const q = mergeOne({}, p, p.id, THREAD);
    for (const [k, d] of Object.entries(newQuestionDefaults())) if (!(k in q)) q[k] = d;
    qs.push(q);
  }
  return qs;
}
function patchTerms(current, list) {
  if (!Array.isArray(list)) bad("terms in a patch must be an array of entries, each with a term");
  if (current != null && !Array.isArray(current)) bad("terms in state.json is not an array");
  const ts = (current || []).slice();
  for (const t of list) {
    if (!isObj(t) || typeof t.term !== "string" || !t.term) bad("every term entry in a patch needs a string term");
    const i = ts.findIndex((x) => isObj(x) && x.term === t.term);
    if (i >= 0) ts[i] = clean(t); else ts.push(clean(t));
  }
  return ts;
}
function applyPatch(state, p, now) {
  if (!isObj(p)) bad("the patch must be a JSON object shaped like state.json");
  const out = { ...state };
  for (const [k, v] of fieldsOf(stampTimes(p, state, now), "the patch")) {
    if (v === null) delete out[k];
    else if (k === "agent") out.agent = mergeOne(out.agent, v, "agent");
    else if (k === "visual") out.visual = mergeOne(out.visual, v, "visual", VISUAL_APPENDS);
    else if (k === "questions") out.questions = patchQuestions(out.questions, v);
    else if (k === "terms") out.terms = patchTerms(out.terms, v);
    else out[k] = clean(v);
  }
  return out;
}

// The shape the page and SKILL.md rely on (the schema at the end of SKILL.md). Every field the
// page reads is checked for the type the render uses it as: a list it maps is an array, and text
// it shows is a string. Text goes through String() on the page, which throws on an object whose
// own toString is not a function, so "any value" is not safe there. Optional fields stay optional.
const STATUSES = ["open", "answered", "deferred", "reopened"];
const ANSWER_KINDS = ["accept", "option", "text"];
// Importance levels and option ratings. A grill without `axes` uses these four; a question
// without `level` and an option without `ratings` render as before (no pill, no chips).
const LEVELS = ["skim", "check", "careful", "yours"];
const RATINGS = ["good", "mixed", "poor", "na"];
// The same shape the page's isSafeMdUrl accepts, so a link the server lets in is one the page shows.
const isHttpUrl = (v) => {
  if (typeof v !== "string" || !/^https?:\/\/[^\s"'<>]+$/.test(v)) return false;
  try { return ["http:", "https:"].includes(new URL(v).protocol); } catch { return false; }
};
const DEFAULT_AXES = [{ key: "ux", name: "User experience" }, { key: "correct", name: "Technical correctness" }, { key: "risk", name: "Risk" }, { key: "cost", name: "Cost" }];
function validateState(s) {
  const need = (ok, msg) => { if (!ok) bad(msg); };
  const str = (v) => typeof v === "string";
  const strs = (v) => Array.isArray(v) && v.every(str);
  const bool = (v) => typeof v === "boolean";
  const count = (v) => Number.isInteger(v) && v >= 0;
  const check = (o, k, ok, msg) => { if (k in o) need(ok(o[k]), msg); };
  const texts = (o, keys, where) => { for (const k of keys) check(o, k, str, `${where}.${k} must be a string`); };
  const messages = (list, where) => {
    need(Array.isArray(list), `${where} must be an array`);
    list.forEach((m, i) => need(isObj(m) && (m.who === "user" || m.who === "agent") && str(m.text) && (m.at === undefined || str(m.at)),
      `${where}[${i}] must be {"who":"user"|"agent","text":"…","at":"ISO"}`));
  };
  for (const k of ["topic", "intent", "doc", "project", "created", "note"]) check(s, k, str, `${k} must be a string`);
  check(s, "canvas", isHttpUrl, "canvas must be an absolute http(s) URL (the header's Canvas link)");
  if ("finished" in s) {
    need(isObj(s.finished), 'finished must be an object ({"doc","visual","at"})');
    texts(s.finished, ["doc", "visual", "at"], "finished");
  }
  if ("agent" in s) {
    need(isObj(s.agent), "agent must be an object");
    check(s.agent, "status", (v) => v === "waiting" || v === "working", 'agent.status must be "waiting" or "working"');
    check(s.agent, "since", str, "agent.since must be an ISO time string");
    check(s.agent, "handled", count, "agent.handled must be a whole number (the seq of the last handled send)");
  }
  if ("terms" in s) {
    need(Array.isArray(s.terms), "terms must be an array");
    s.terms.forEach((t, i) => {
      need(isObj(t) && str(t.term), `terms[${i}] needs a string term`);
      const w = `term ${JSON.stringify(t.term)}`;
      check(t, "def", str, `${w}: def must be a string`);
      check(t, "avoid", strs, `${w}: avoid must be an array of strings`);
    });
  }
  let axisKeys = DEFAULT_AXES.map((a) => a.key);
  if ("axes" in s) {
    need(Array.isArray(s.axes) && s.axes.length > 0, 'axes must be a non-empty array of {"key","name"}; leave it out (patch null) for the default four');
    const seen = new Set();
    s.axes.forEach((a, i) => {
      need(isObj(a) && str(a.key) && a.key.trim() !== "" && str(a.name) && a.name.trim() !== "", `axes[${i}] must be {"key","name"} with a non-empty string key and name`);
      need(!seen.has(a.key), `axis key ${a.key} appears twice in axes`); seen.add(a.key);
    });
    axisKeys = s.axes.map((a) => a.key);
  }
  need(Array.isArray(s.questions), "questions must be an array");
  const ids = new Set();
  s.questions.forEach((q, i) => {
    need(isObj(q) && str(q.id) && q.id !== "", `questions[${i}] needs a string id`);
    const w = q.id;
    need(!ids.has(w), `question id ${w} appears twice`); ids.add(w);
    need(Number.isFinite(q.round), `${w}.round must be a number`);
    need(str(q.title), `${w}.title must be a string`);
    need(STATUSES.includes(q.status), `${w}.status must be one of ${STATUSES.join("|")}`);
    need(isObj(q.rec), `${w}.rec must be an object ({"option","why"}, {"options","why"} or {"text","why"})`);
    texts(q.rec, ["option", "text", "why"], `${w}.rec`);
    check(q.rec, "options", strs, `${w}.rec.options must be an array of option letters`);
    check(q, "multi", bool, `${w}.multi must be true or false`);
    check(q, "body", str, `${w}.body must be a string`);
    check(q, "image", imageName, `${w}.image must be a file name in the session folder ending in .${Object.keys(IMAGE_TYPES).join(", .")} (no folders)`);
    check(q, "imageLink", isHttpUrl, `${w}.imageLink must be an absolute http(s) URL (clicking the picture opens it, e.g. the drawing board at that drawing)`);
    check(q, "deps", strs, `${w}.deps must be an array of question ids`);
    check(q, "options", (v) => Array.isArray(v) && v.every((x) => isObj(x) && str(x.k) && (!("text" in x) || str(x.text))),
      `${w}.options must be an array of {"k","text"} with string k and text`);
    check(q, "level", (v) => LEVELS.includes(v), `${w}.level must be one of ${LEVELS.join("|")}`);
    check(q, "levelReason", str, `${w}.levelReason must be a string`);
    if ("level" in q) need(str(q.levelReason) && q.levelReason.trim() !== "", `${w}.levelReason is required with a level: a short line saying what drove it ("high stakes, close call")`);
    (q.options || []).forEach((o, i) => {
      if (!("ratings" in o)) return;
      const where = `${w}.options[${i}].ratings`;
      // Your call means the axes do not separate the options, so ratings there would be noise.
      need(q.level !== "yours", `${w} is a Your-call question (level "yours"), so its options carry no ratings: drop ${where}`);
      need(isObj(o.ratings), `${where} must be an object from axis key to ${RATINGS.join("|")}`);
      for (const [k, v] of Object.entries(o.ratings)) {
        need(axisKeys.includes(k), `${where}: ${k} is not an axis of this grill (axes: ${axisKeys.join(", ")})`);
        need(RATINGS.includes(v), `${where}.${k} must be one of ${RATINGS.join("|")}`);
      }
    });
    if ("answer" in q) {
      need(isObj(q.answer) && ANSWER_KINDS.includes(q.answer.kind), `${w}.answer.kind must be one of ${ANSWER_KINDS.join("|")}`);
      texts(q.answer, ["option", "text"], `${w}.answer`);
      check(q.answer, "options", strs, `${w}.answer.options must be an array of option letters`);
    }
    if ("explore" in q) {
      const e = q.explore;
      need(isObj(e) && Array.isArray(e.rows), `${w}.explore must be {"at","rows":[…]}`);
      check(e, "at", str, `${w}.explore.at must be an ISO time string`);
      e.rows.forEach((r, i) => {
        const where = `${w}.explore.rows[${i}]`;
        need(isObj(r), `${where} must be {"option","pros":[…],"cons":[…]}`);
        check(r, "option", str, `${where}.option must be a string`);
        for (const k of ["pros", "cons"]) check(r, k, strs, `${where}.${k} must be an array of strings`);
      });
    }
    for (const k of ["durable", "updated", "answered_for_you"]) check(q, k, bool, `${w}.${k} must be true or false`);
    if ("thread" in q) messages(q.thread, `${w}.thread`);
  });
  if ("visual" in s) {
    const v = s.visual;
    need(isObj(v), "visual must be an object");
    check(v, "kind", (x) => x === "prototype" || x === "diagram", 'visual.kind must be "prototype" or "diagram"');
    check(v, "version", count, "visual.version must be a whole number");
    need("kind" in v && "version" in v, "visual needs kind and version; the first Visualize draw creates it (version 0)");
    check(v, "stale", bool, "visual.stale must be true or false");
    texts(v, ["note", "at"], "visual");
    check(v, "drawing", (x) => isObj(x) && (!("since" in x) || str(x.since)), 'visual.drawing must be {"since":"ISO","seq":N}');
    check(v, "queued", strs, "visual.queued must be an array of strings");
    if ("thread" in v) messages(v.thread, "visual.thread");
  }
}

function validateAxesChange(previous, next) {
  const hasRatings = (s) => Array.isArray(s.questions) && s.questions.some((q) => Array.isArray(q?.options)
    && q.options.some((o) => isObj(o?.ratings) && Object.keys(o.ratings).length > 0));
  if (!hasRatings(previous) || !hasRatings(next)) return;
  const axes = (s) => JSON.stringify((s.axes ?? DEFAULT_AXES).map(({ key, name }) => [key, name]));
  if (axes(previous) !== axes(next)) bad("axes cannot change while ratings remain; choose axes before rating options");
}

// Only the pictures this patch names: a typo, or state written before the picture, fails here
// rather than as a broken image on the phone.
function validateImagesExist(session, p) {
  for (const q of Array.isArray(p.questions) ? p.questions : []) {
    if (isObj(q) && q.image != null && !imagePath(session, q.image)) bad(`${q.id}.image: no file ${q.image} in ${session}; write the picture there first`);
  }
}

// ---- card numbers: one lock protocol with the bot (deck_cards.py) and plan mode (deck.py) ----
// GRILL_HOME/.card-ids.lock is a persistent flock file (never deleted) guarding the counter
// GRILL_HOME/.card-ids.json {"top": N}, the highest number handed out. A new number is
// max(highest qN on any tab, top) + 1, so numbers never repeat across projects.
// Every patch also holds GRILL_HOME/.patch.lock around its whole read/modify/write of state.json.
// Order is always card-ids then patch: the bot holds .card-ids.lock while it calls `patch` with
// explicit ids, so a patch without "next" takes only .patch.lock and never waits on the bot.
// Node has no flock, so `patch` runs itself again under flock(1) (util-linux, same lock as fcntl.flock).
const NEXT_ID = "next";
const idsLockFile = path.join(HOME, ".card-ids.lock");
const idsFile = path.join(HOME, ".card-ids.json");
const patchLockFile = path.join(HOME, ".patch.lock");
const LOCK_WAIT_S = "60", LOCK_BUSY = 75;
function relockPatch(session, text, wantsIds) {
  fs.mkdirSync(HOME, { recursive: true });
  const lock = (file) => ["-w", LOCK_WAIT_S, "-E", String(LOCK_BUSY), file];
  const args = [...(wantsIds ? [...lock(idsLockFile), "flock"] : []), ...lock(patchLockFile), process.execPath, SELF, "patch", "--session", session];
  const r = spawnSync("flock", args, { input: text, stdio: ["pipe", "inherit", "inherit"], env: { ...process.env, GRILL_PATCH_LOCKED: wantsIds ? "ids" : "patch" } });
  if (r.error) die(`could not take the Deck's write lock (flock: ${r.error.code || oneLine(r.error.message)}); state.json unchanged`, 1);
  if (r.status === LOCK_BUSY) die(`the Deck stayed busy for ${LOCK_WAIT_S} s (another writer holds its lock); state.json unchanged`, 1);
  process.exit(r.status ?? 1);
}
function topCardId() {
  let top = 0;
  for (const key of subdirs(sessionsDir)) for (const id of subdirs(path.join(sessionsDir, key))) {
    let st;
    try { st = JSON.parse(fs.readFileSync(path.join(sessionsDir, key, id, "state.json"), "utf8")); } catch { continue; }
    for (const q of isObj(st) && Array.isArray(st.questions) ? st.questions : []) {
      const m = isObj(q) && /^q(\d+)$/.exec(String(q.id));
      if (m) top = Math.max(top, Number(m[1]));
    }
  }
  return top;
}
function nextCardIds(count) {
  let kept = 0;
  try { const t = JSON.parse(fs.readFileSync(idsFile, "utf8")).top; if (Number.isInteger(t) && t > 0) kept = t; } catch { /* no counter yet */ }
  const first = Math.max(topCardId(), kept) + 1;
  return Array.from({ length: count }, (_, i) => `q${first + i}`);
}

function cmdPatch(o) {
  const session = mustSession(o);
  const file = path.join(session, "state.json");
  let text;
  if (o.file !== undefined) {
    if (o.file === true) die("--file needs a path");
    try { text = fs.readFileSync(path.resolve(o.file), "utf8"); } catch (e) { die(`cannot read the patch file ${o.file}: ${e.code || oneLine(e.message)}`); }
  } else {
    // tty.isatty, not process.stdin.isTTY: touching process.stdin creates a stream that makes fd 0
    // non-blocking, and the read below would then fail with EAGAIN if the patch has not arrived yet.
    if (tty.isatty(0)) die("no patch: pipe a JSON patch on stdin or pass --file <path>");
    try { text = fs.readFileSync(0, "utf8"); } catch (e) { die(`cannot read the patch from stdin: ${e.code || oneLine(e.message)}`); }
  }
  if (!text.trim()) die("empty patch: send a JSON object shaped like state.json");
  let p;
  try { p = JSON.parse(text); } catch (e) { die(`the patch is not valid JSON (state.json unchanged): ${oneLine(e.message)}`); }
  if (!fs.existsSync(file)) die(`no state.json in ${session}; \`new\` creates it`);
  const wantsIds = isObj(p) && Array.isArray(p.questions) && p.questions.some((q) => isObj(q) && q.id === NEXT_ID);
  const held = process.env.GRILL_PATCH_LOCKED;
  if (!held) return relockPatch(session, text, wantsIds);
  if (wantsIds && held !== "ids") die('a question with id "next" needs the card-id lock; run patch without GRILL_PATCH_LOCKED');
  let ids = [];
  if (wantsIds) {
    ids = nextCardIds(p.questions.filter((q) => isObj(q) && q.id === NEXT_ID).length);
    let n = 0;
    p = { ...p, questions: p.questions.map((q) => (isObj(q) && q.id === NEXT_ID ? { ...q, id: ids[n++] } : q)) };
  }
  let state;
  try { state = JSON.parse(fs.readFileSync(file, "utf8")); } catch (e) { die(`state.json in ${session} is not valid JSON, so it was not patched: ${oneLine(e.message)}`); }
  let next;
  try { next = applyPatch(state, p, new Date().toISOString()); validateState(next); validateAxesChange(state, next); validateImagesExist(session, p); } catch (e) {
    // Every failure owes the caller one line, never a stack trace: an error the merge never
    // expected (a patch nested deep enough to overflow clean, say) reports the same way.
    die(e instanceof PatchError ? `patch rejected (state.json unchanged): ${oneLine(e.message)}`
      : `could not apply the patch (state.json unchanged): ${oneLine(e.message)}`);
  }
  let bytes;
  // The counter first: a number it hands out is never handed out again, even if the write fails.
  if (ids.length) try { writeJson(idsFile, { top: Number(ids.at(-1).slice(1)) }); } catch (e) { die(`could not save the card counter: ${e.code || oneLine(e.message)}`, 1); }
  try { bytes = writeJson(file, next); } catch (e) { die(`could not write state.json: ${e.code || oneLine(e.message)}`, 1); }
  // One short line, never the state itself: keeping the state out of the agent's context is the point.
  const qs = next.questions;
  print({ ok: true, questions: qs.length, open: qs.filter(isOpen).length, handled: Number(next.agent && next.agent.handled) || 0, bytes, ...(ids.length ? { ids } : {}) });
}

const o = parseArgs(process.argv.slice(2));
const cmds = { new: cmdNew, serve: cmdServe, sessions: cmdSessions, pending: cmdPending, wait: cmdWait, url: cmdUrl, patch: cmdPatch, token: cmdToken, ui: cmdUi };
// own keys only: `toString` and friends are inherited, not subcommands
// serve --detach is async; an unexpected failure still owes the caller one line, not a stack trace.
Promise.resolve((Object.hasOwn(cmds, o._[0] ?? "") ? cmds[o._[0]]
  : () => die("usage: server.mjs new|serve|sessions|pending|wait|url|patch|token|ui [--session DIR | --deck] ..."))(o))
  .catch((e) => die(oneLine(e && e.message ? e.message : e), 1));
