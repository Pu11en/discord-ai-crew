// Browser check of Deck tabs (specs/deck-tabs) against a real `serve --deck`, at phone size and
// desktop size. Needs Playwright with Chromium:
//   PLAYWRIGHT_PKG=/path/to/node_modules/@playwright/test/index.mjs node test/deck-tabs.e2e.mjs
// SHOTS=<dir> also saves screenshots for review.
import { spawn, execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname, basename } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_PKG || "@playwright/test");
const SERVER = join(dirname(fileURLToPath(import.meta.url)), "..", "server.mjs");
const home = mkdtempSync(join(tmpdir(), "deck-tabs-e2e-home-"));
const env = { ...process.env, GRILL_HOME: home };
const cli = (args, input, cwd) => execFileSync(process.execPath, [SERVER, ...args], { encoding: "utf8", env, input, cwd });
const folder = (name) => { const d = join(mkdtempSync(join(tmpdir(), "deck-tabs-e2e-")), name); mkdirSync(d); return d; };
const newSession = (cwd, topic) => JSON.parse(cli(["new", "--topic", topic], undefined, cwd)).session;
const patch = (s, p) => cli(["patch", "--session", s], JSON.stringify(p));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const shots = process.env.SHOTS; if (shots) mkdirSync(shots, { recursive: true });
const q = (id, round, title, extra = {}) => ({ id, round, title, body: "Plain words for the phone.", rec: { option: "A", why: "Simplest." },
  options: [{ k: "A", text: "Yes, like this" }, { k: "B", text: "No, the other way" }], ...extra });

// shop: one session (older). relay: an older Jog session, finished but with one card still open, and
// a newer session with two rounds, a canvas and a picture.
const shop = newSession(folder("shop"), "Shop page");
patch(shop, { canvas: "https://example.com/shop-board", agent: { status: "waiting" }, questions: [q("q1", 1, "Which product photo goes first?")] });
await sleep(1100);
const relay = folder("relay");
const jog = newSession(relay, "Jog");
patch(jog, { agent: { status: "waiting" }, questions: [q("q1", 1, "Keep the Jog card short?"), q("q2", 1, "Jog after every reply?", { status: "answered", answer: { kind: "accept", option: "A" } })] });
patch(jog, { finished: { doc: "docs/jog.md" } });
await sleep(1100);
const open = newSession(relay, "Open decisions");
writeFileSync(join(open, "plan.svg"), '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="240" viewBox="0 0 600 240"><rect width="600" height="240" fill="#dbe7f3"/><rect x="20" y="20" width="560" height="40" fill="#2f5d8a"/></svg>');
patch(open, { canvas: "https://example.com/relay-board", agent: { status: "waiting" }, questions: [
  q("q1", 1, "Name the planning page Deck?", { status: "answered", answer: { kind: "accept", option: "A" } }),
  q("q2", 1, "Tabs per project?"),
  q("q3", 2, "Show the picture on the card?", { image: "plan.svg" }),
] });

const child = spawn(process.execPath, [SERVER, "serve", "--deck", "--port", "0"], { env, stdio: ["ignore", "pipe", "inherit"] });
const url = await new Promise((res) => { let b = ""; child.stdout.on("data", (d) => { b += d; const i = b.indexOf("\n"); if (i >= 0) res(JSON.parse(b.slice(0, i)).url); }); });
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
const ok = [];
const texts = (page, sel) => page.locator(sel).allTextContents();
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  await page.goto(url);
  await page.waitForSelector("#tabs .tab");
  await page.waitForSelector("nav .item");

  // ---- one tab per project folder, newest first; relay's two sessions share one tab ----
  assert.deepEqual(await texts(page, "#tabs .tab"), ["Answer first4", "relay3", "shop1"], "names with open counts; Answer first leads the row");
  assert.equal(await page.getAttribute('#tabs .tab[aria-selected="true"]', "data-key"), basename(dirname(open)));
  assert.match(page.url(), /#p=/, "the open tab is in the address");
  ok.push("one tab per project folder");

  // ---- newest round on top, then older sessions, then the tab's own Done group ----
  const heads = await texts(page, "nav .round");
  assert.deepEqual(heads.map((h) => h.replace(/\s+/g, " ").trim()), [
    "Round 2 · current · Open decisions1", "Round 1 · Open decisions1", "Round 1 · Jog1", "▸ Done (2)",
  ]);
  assert.deepEqual(await texts(page, "nav .item .id"), ["Q3", "Q2", "Q1"], "cards show their own ids");
  assert.ok((await texts(page, "nav .item .t")).includes("Keep the Jog card short?"), "a finished session's open card stays on the tab");
  assert.equal(await page.textContent(".card h2"), "Show the picture on the card?", "the newest round's card opens first");
  assert.match(await page.textContent(".crumb"), /^Q3 · round 2/);
  ok.push("newest round on top, closed session's open card kept, own Done group");

  // ---- canvas link, picture, hidden controls, phone width ----
  assert.equal(await page.getAttribute("#canvas-link", "href"), "https://example.com/relay-board");
  await page.waitForFunction(() => { const i = document.querySelector(".card img.q-image"); return i && i.complete && i.naturalWidth > 0; });
  assert.equal(await page.locator("footer").isVisible(), false, "controls stay hidden by default");
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= 390), "no sideways scroll at 390px");
  const tabBox = await page.locator("#tabs .tab").first().boundingBox();
  assert.ok(tabBox.height >= 44, "tabs are full-size tap targets on a phone");
  if (shots) await page.screenshot({ path: join(shots, "phone-relay.png") });
  ok.push("canvas link, picture, hidden controls, 390px");

  // ---- Answer first: every project's open cards in one ranked list, each with its project and a why line ----
  await page.click('#tabs .tab:has-text("Answer first")');
  await page.waitForFunction(() => document.querySelectorAll("nav .item.ranked").length === 4);
  assert.equal((await texts(page, "nav .item.ranked .why-here")).filter(Boolean).length, 4, "each card says why it is here");
  assert.match(await page.textContent(".crumb"), /relay|shop/, "the open card names its project");
  ok.push("Answer first mixes every tab's open cards");

  // ---- switching tabs: its own cards and canvas; reload keeps the tab ----
  await page.click('#tabs .tab:has-text("shop")');
  await page.waitForFunction(() => document.querySelector(".card h2")?.textContent === "Which product photo goes first?");
  assert.deepEqual(await texts(page, "nav .item .t"), ["Which product photo goes first?"]);
  assert.equal(await page.getAttribute("#canvas-link", "href"), "https://example.com/shop-board");
  assert.equal(await page.locator("nav .round").count(), 1, "no Done group on a tab with nothing done");
  await page.reload();
  await page.waitForFunction(() => document.querySelector(".card h2")?.textContent === "Which product photo goes first?");
  assert.equal(await page.textContent('#tabs .tab[aria-selected="true"]'), "shop1", "reload keeps the tab");
  if (shots) await page.screenshot({ path: join(shots, "phone-shop.png") });
  ok.push("each tab has its own cards and canvas; reload keeps the tab");

  // ---- a new session in a new folder shows as its own tab without a reload ----
  const t0 = Date.now();
  const ebay = newSession(folder("eBay"), "Listings");
  patch(ebay, { agent: { status: "waiting" }, questions: [q("q1", 1, "Which listing template?")] });
  await page.waitForSelector('#tabs .tab:has-text("eBay")', { timeout: 60_000 });
  const secs = Math.round((Date.now() - t0) / 1000);
  await page.click('#tabs .tab:has-text("eBay")');
  await page.waitForFunction(() => document.querySelector(".card h2")?.textContent === "Which listing template?");
  assert.equal(await page.locator("#canvas-link").isVisible(), false, "no canvas on this tab, no link");
  if (shots) await page.screenshot({ path: join(shots, "phone-ebay.png") });
  ok.push(`a new eBay session showed as a tab in ${secs}s`);

  // ---- with controls shown, a Send on a merged tab goes to the card's own session ----
  cli(["ui", "--controls", "shown"]);
  await page.goto(url + "#p=" + encodeURIComponent(basename(dirname(open))));
  await page.waitForSelector("#send");
  await page.click('nav .item:has-text("Keep the Jog card short?")');
  await page.click('.opt[data-opt="B"]');
  await page.click("#send");
  const lastEvent = (s) => readFileSync(join(s, "events.jsonl"), "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l)).pop();
  for (let i = 0; i < 30 && !lastEvent(jog); i++) await sleep(100);
  assert.deepEqual(lastEvent(jog).actions, [{ q: "q1", type: "answer", kind: "option", option: "B" }]);
  assert.equal(readFileSync(join(open, "events.jsonl"), "utf8"), "", "the other session got nothing");
  await sleep(300);
  assert.equal(await page.locator("nav .item .mark.pending").count(), 0, "a finished session has no agent: no spinner waits for it");
  assert.equal(await page.isEnabled("#send") || (await page.textContent("#send")) === "Send to Agent", true);
  // An open session's card: the spinner stays until that session handles the send.
  await page.click('nav .item:has-text("Tabs per project?")');
  await page.click('.opt[data-opt="A"]');
  await page.click("#send");
  await page.waitForSelector("nav .item .mark.pending");
  for (let i = 0; i < 30 && !lastEvent(open); i++) await sleep(100);
  const ev = lastEvent(open);
  assert.deepEqual(ev.actions, [{ q: "q2", type: "answer", kind: "accept", option: "A" }]);
  patch(open, { agent: { handled: ev.seq }, questions: [{ id: "q2", status: "answered", answer: { kind: "accept", option: "A" } }] });
  await page.waitForFunction(() => !document.querySelector("nav .item .mark.pending"));
  cli(["ui", "--controls", "hidden"]);
  ok.push("a Send goes to the card's own session; it waits only for a session that has an agent");

  // ---- desktop: today's three columns with the tab row under the header ----
  const desk = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  await desk.goto(url + "#p=" + encodeURIComponent(basename(dirname(open))));
  await desk.waitForSelector("nav .item");
  const h = await desk.locator("header").boundingBox(), t = await desk.locator("#tabs").boundingBox(), n = await desk.locator("nav").boundingBox();
  assert.ok(Math.abs(t.y - (h.y + h.height)) <= 1 && Math.abs(n.y - (t.y + t.height)) <= 1, "header, tabs, then the columns");
  assert.equal(Math.round(n.width), 260, "the question list keeps its width");
  if (shots) await desk.screenshot({ path: join(shots, "desktop-relay.png") });
  ok.push("desktop layout keeps its columns");

  // ---- a one-session page has no tab row ----
  const one = spawn(process.execPath, [SERVER, "serve", "--session", open, "--port", "0"], { env, stdio: ["ignore", "pipe", "ignore"] });
  const oneUrl = await new Promise((res) => { let b = ""; one.stdout.on("data", (d) => { b += d; const i = b.indexOf("\n"); if (i >= 0) res(JSON.parse(b.slice(0, i)).url); }); });
  try {
    const p1 = await browser.newPage({ viewport: { width: 390, height: 844 } });
    await p1.goto(oneUrl);
    await p1.waitForSelector("nav .item");
    assert.equal(await p1.locator("#tabs").isVisible(), false);
    assert.deepEqual((await texts(p1, "nav .round")).map((x) => x.replace(/\s+/g, " ").trim()).slice(0, 2), ["Round 2 · current1", "▸ Done (2)"], "rounds read as before");
    if (shots) await p1.screenshot({ path: join(shots, "phone-one-session.png") });
  } finally { one.kill(); }
  ok.push("a one-session page shows no tabs and reads as before");
  console.log(`deck-tabs e2e: passed (${ok.join("; ")})`);
} finally {
  await browser.close();
  child.kill();
}
