// Browser check of the 9 Dec Deck changes against a real `serve --deck` (made-up cards only), desktop and phone size:
//   - q655 E: on a project tab the 3 Skim cards render inside one quick-list block (title and my pick each)
//     before the 2 Decide carefully cards; a card marked first: 1 renders above the quick list.
//   - q656 A: every tab, Answer first too, shows the answer-words line once, at its top; the Answer first tab is
//     otherwise exactly as before (compared with the page as it was at OLD_REF, default b248146).
//   - q653 A: a card marked trying: true (card level, as the bot writes it; or answer.trying) shows a small Trying tag;
//     other cards do not.
// Needs Playwright with Chromium:
//   PLAYWRIGHT_PKG=/path/to/node_modules/@playwright/test/index.mjs node test/quick-list.e2e.mjs
// SHOT=<file.png> saves a desktop screenshot of the test tab; SHOTS=<dir> also saves phone ones.
import { spawn, execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname, basename } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_PKG || "@playwright/test");
const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const SERVER = join(ROOT, "server.mjs");
const OLD_REF = process.env.OLD_REF || "b248146";
const WORDS = "Say: <number> yes · <number>, <bold word> · yes except <numbers> · explain / show me / skip / your call <number> · add trying to try it";
const home = mkdtempSync(join(tmpdir(), "quick-list-e2e-home-"));
const env = { ...process.env, GRILL_HOME: home };
const cli = (args, input, cwd) => execFileSync(process.execPath, [SERVER, ...args], { encoding: "utf8", env, input, cwd });
const folder = (name) => { const d = join(mkdtempSync(join(tmpdir(), "quick-list-e2e-")), name); mkdirSync(d); return d; };
const newSession = (cwd, topic) => JSON.parse(cli(["new", "--topic", topic], undefined, cwd)).session;
const patch = (s, p) => cli(["patch", "--session", s], JSON.stringify(p));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const shots = process.env.SHOTS; if (shots) mkdirSync(shots, { recursive: true });
const card = (id, level, title, options, extra = {}) => ({ id, round: 1, title, body: "Made-up card for the test.", level, levelReason: level === "skim" ? "low stakes" : "high stakes, close call",
  options: options.map((text, i) => ({ k: "AB"[i], text })), rec: { option: "A", why: "Simplest." }, ...extra });

// shop: 2 careful + 3 skim open, two answered "trying" (card level as the bot writes it, and answer level), one answered for them. garden (newer): a check card and a Got it card.
const shop = newSession(folder("shop"), "Shop page");
patch(shop, { agent: { status: "waiting" }, questions: [
  card("q1", "careful", "Which price should the big gift box have?", ["$40, same as the small box plus $10", "$55, like the shop down the road"]),
  card("q2", "careful", "Who gets the order list each morning?", ["Sam, by text at 7 am", "You, by email"]),
  card("q3", "skim", "Keep the shop name in the footer?", ["**Footer** stays as it is", "Drop it"]),
  card("q4", "skim", "Same photo size on every product page?", ["**Same size** everywhere", "Let each photo pick"]),
  card("q5", "skim", "Show prices with the dollar sign?", ["**Dollar sign** on, like $40", "Just the number"]),
  card("q6", "yours", "Which colour for the Buy button?", ["**Green**", "Blue"], { status: "answered", answer: { kind: "option", option: "A" }, trying: true, come_back: "2026-12-12" }),
  card("q10", "check", "Show the opening hours on the front page?", ["**Hours** at the top", "In the footer"], { status: "answered", answer: { kind: "option", option: "A", trying: true } }),
  card("q7", "check", "Send the usual thank-you email after each order?", ["**Thank-you** email on", "Off"], { status: "answered", answer: { kind: "accept", option: "A" }, answered_for_you: true }),
] });
await sleep(1100);
const garden = newSession(folder("garden"), "Garden plan");
patch(garden, { agent: { status: "waiting" }, questions: [
  card("q8", "check", "Water the beds at 6 am?", ["**6 am**, before the heat", "8 pm"]),
  card("q9", undefined, "The new hose arrives Friday", ["Got it"], { level: undefined, levelReason: undefined }),
] });
const keyOf = (s) => basename(dirname(s));

function serve(server) {
  const child = spawn(process.execPath, [server, "serve", "--deck", "--port", "0"], { env, stdio: ["ignore", "pipe", "inherit"] });
  const url = new Promise((res) => { let b = ""; child.stdout.on("data", (d) => { b += d; const i = b.indexOf("\n"); if (i >= 0) res(JSON.parse(b.slice(0, i)).url); }); });
  return { child, url };
}
const now = serve(SERVER);
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
const ok = [];
const clean = (s) => s.replace(/\s+/g, " ").trim();
// Everything in the nav, in order: [kind, card id or heading, inside the quick list?]
const navOrder = (page) => page.evaluate(() => [...document.querySelectorAll("nav .answer-words, nav .round, nav .item")].map((el) => [
  el.classList.contains("item") ? "item" : el.classList.contains("round") ? "round" : "words",
  el.classList.contains("item") ? el.dataset.q.split("@")[0] : el.textContent.replace(/\s+/g, " ").trim(),
  !!el.closest(".quick-list")]));
async function openTab(page, key) {
  await page.click(`#tabs .tab[data-key="${key}"]`);
  await page.waitForFunction((k) => document.querySelector('#tabs .tab[aria-selected="true"]')?.dataset.key === k && document.querySelector("nav .item, nav .empty:not(:empty)"), key);
  await page.waitForFunction(() => !/Connecting/.test(document.querySelector("nav").textContent));
}
async function wordsOnce(page, where) {
  const w = await page.evaluate(() => [...document.querySelectorAll(".answer-words")].map((el) => ({ text: el.textContent, top: el === document.querySelector("nav").firstElementChild,
    visible: el.getBoundingClientRect().height > 0 && el.getBoundingClientRect().top >= document.querySelector("nav").getBoundingClientRect().top - 1 })));
  assert.equal(w.length, 1, `${where}: the answer-words line shows once`);
  assert.equal(w[0].text, WORDS, `${where}: it reads the fixed words`);
  assert.ok(w[0].top && w[0].visible, `${where}: it is the first thing at the top of the tab, in view (the list is not scrolled past it)`);
}
try {
  const url = await now.url;
  for (const [size, viewport] of [["desktop", { width: 1280, height: 860 }], ["phone", { width: 390, height: 844 }]]) {
    const page = await browser.newPage({ viewport });
    await page.goto(url);
    await page.waitForSelector("#tabs .tab");

    // ---- shop: 3 skim inside one quick-list block, before the 2 careful ----
    await openTab(page, keyOf(shop));
    await wordsOnce(page, `${size} shop`);
    assert.deepEqual(await navOrder(page), [
      ["words", WORDS, false],
      ["round", "Quick list3", true], ["item", "q3", true], ["item", "q4", true], ["item", "q5", true],
      ["round", "Round 1 · current2", false], ["item", "q1", false], ["item", "q2", false],
      ["round", "▸ Done (3)", false],
    ], `${size}: line, then the quick list with the 3 skim cards, then the 2 careful cards, then Done`);
    assert.equal(await page.locator("nav .quick-list").count(), 1, `${size}: one quick-list block`);
    assert.equal(await page.textContent(".card h2"), "Keep the shop name in the footer?", `${size}: the card shown first is the top of the list`);
    assert.deepEqual((await page.locator("nav .quick-list .item").allTextContents()).map(clean), [
      "Q3Keep the shop name in the footer?My pick: A · Footer stays as it is",
      "Q4Same photo size on every product page?My pick: A · Same size everywhere",
      "Q5Show prices with the dollar sign?My pick: A · Dollar sign on, like $40",
    ], `${size}: each quick line has the title and my pick`);
    assert.equal(await page.locator("nav .quick-list .pick strong").count(), 3, `${size}: bold first words stay bold`);
    const lines = await page.locator("nav .quick-list .item").evaluateAll((els) => els.map((e) => e.getBoundingClientRect().height));
    const big = await page.locator('nav .item[data-q^="q1@"]').evaluate((e) => e.getBoundingClientRect().height);
    assert.ok(lines.every((h) => h < 90), `${size}: quick lines stay compact (${lines.join(", ")}px)`);
    assert.ok(big > 0, "the careful card still shows below");
    if (shots) await page.screenshot({ path: join(shots, `${size}-quick-list.png`) });

    // tapping a quick line opens that card as before
    await page.click('nav .quick-list .item[data-q^="q4@"]');
    await page.waitForFunction(() => document.querySelector(".card h2")?.textContent === "Same photo size on every product page?");
    await page.close();
  }
  ok.push("3 skim cards in one quick list before the 2 careful (desktop and phone)");

  // ---- first: 1 still renders above the quick list ----
  patch(shop, { questions: [{ id: "q2", first: 1 }] });
  const page = await browser.newPage({ viewport: { width: 1280, height: 860 } });
  await page.goto(url);
  await page.waitForSelector("#tabs .tab");
  await openTab(page, keyOf(shop));
  await page.waitForFunction(() => document.querySelector("nav .round")?.textContent.startsWith("Most important"));
  assert.deepEqual(await navOrder(page), [
    ["words", WORDS, false],
    ["round", "Most important1", false], ["item", "q2", false],
    ["round", "Quick list3", true], ["item", "q3", true], ["item", "q4", true], ["item", "q5", true],
    ["round", "Round 1 · current1", false], ["item", "q1", false],
    ["round", "▸ Done (3)", false],
  ], "the card marked first: 1 is above the quick list; the other careful card stays below");
  await wordsOnce(page, "shop with a first card");
  assert.equal(await page.textContent(".card h2"), "Who gets the order list each morning?", "the card marked first is the one shown first");
  if (process.env.SHOT) { mkdirSync(dirname(process.env.SHOT), { recursive: true }); await page.screenshot({ path: process.env.SHOT }); }
  ok.push("a card marked first: 1 renders above the quick list");

  // ---- trying tag: q6 (card marked trying, the bot's way) and q10 (answer.trying) have it; q7 (answered for you) and an open card do not ----
  const tagOn = async (id, title) => {
    if (!(await page.locator(`nav .item[data-q^="${id}@"]`).count())) await page.click("nav .round.done-row");
    await page.click(`nav .item[data-q^="${id}@"]`);
    await page.waitForFunction((t) => document.querySelector(".card h2")?.textContent === t, title);
    return page.locator(".card .trying");
  };
  const tag = await tagOn("q6", "Which colour for the Buy button?");
  assert.equal(await tag.count(), 1, "the trying card has one tag");
  assert.equal((await tag.textContent()).trim().toLowerCase(), "trying");
  const look = await tag.evaluate((el) => ({ color: getComputedStyle(el).color, h: el.getBoundingClientRect().height }));
  const [r, g, b] = look.color.match(/\d+/g).map(Number);
  assert.ok(r > b + 60 && g > b + 30, `the tag is the yellow 'answered for you' style (${look.color})`);
  assert.ok(look.h < 40, `the tag is small (${look.h}px high)`);
  if (shots) await page.locator(".card").screenshot({ path: join(shots, "trying-tag.png") });
  const tag2 = await tagOn("q10", "Show the opening hours on the front page?");
  assert.equal(await tag2.count(), 1, "an answer marked trying shows the tag too");
  assert.equal((await tag2.textContent()).trim().toLowerCase(), "trying");
  assert.equal(await (await tagOn("q7", "Send the usual thank-you email after each order?")).count(), 0, "an answered-for-you card has no Trying tag");
  assert.equal(await page.locator(".card .afy").count(), 1, "(it keeps its own tag)");
  assert.equal(await (await tagOn("q3", "Keep the shop name in the footer?")).count(), 0, "an open card has no Trying tag");
  ok.push("Trying tag only on the trying card");

  // ---- garden: the line once at the top, the Got it card in the quick list ----
  await openTab(page, keyOf(garden));
  await wordsOnce(page, "garden");
  assert.deepEqual(await navOrder(page), [["words", WORDS, false], ["round", "Quick list1", true], ["item", "q9", true], ["round", "Round 1 · current1", false], ["item", "q8", false]],
    "the info card joins the quick list; the check card stays below");
  assert.equal(clean(await page.locator("nav .quick-list .item").textContent()), "Q9The new hose arrives FridayGot it");
  ok.push("every project tab has the line once at its top");

  // ---- Answer first: the same line, otherwise the page exactly as it was at OLD_REF ----
  const snap = async (p) => {
    await openTab(p, "answer-first");
    await p.waitForSelector("nav .item.ranked");
    return p.evaluate(() => ({ nav: [...document.querySelector("nav").children].filter((el) => !el.classList.contains("answer-words")).map((el) => el.outerHTML).join("\n"),
      main: document.querySelector("main").innerHTML, quick: document.querySelectorAll("nav .quick-list").length }));
  };
  const after = await snap(page);
  await wordsOnce(page, "answer first");
  assert.equal(after.quick, 0, "Answer first has no quick list");
  const oldDir = mkdtempSync(join(tmpdir(), "quick-list-e2e-old-"));
  for (const f of ["server.mjs", "answer-first.mjs", "markdown.mjs"]) copyFileSync(join(ROOT, f), join(oldDir, f));
  writeFileSync(join(oldDir, "page.html"), execFileSync("git", ["show", `${OLD_REF}:page.html`], { cwd: ROOT, encoding: "utf8" }));
  const old = serve(join(oldDir, "server.mjs"));
  try {
    const p2 = await browser.newPage({ viewport: { width: 1280, height: 860 } });
    await p2.goto(await old.url);
    await p2.waitForSelector("#tabs .tab");
    const before = await snap(p2);
    assert.equal(await p2.locator(".answer-words").count(), 0, "(the old page had no line)");
    assert.equal(after.nav, before.nav, "Answer first list: same as before, apart from the line");
    assert.equal(after.main, before.main, "Answer first card: same as before");
  } finally { old.child.kill(); }
  ok.push("Answer first unchanged apart from the line");
  console.log(`quick-list e2e: passed (${ok.join("; ")})`);
} finally {
  await browser.close();
  now.child.kill();
}
