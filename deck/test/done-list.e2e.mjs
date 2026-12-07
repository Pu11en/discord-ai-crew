// Browser check of "answered cards fold away" against a real `serve --deck`, phone size and desktop size:
// with 120 answered (some deferred) and 7 open cards, only the 7 show plus one "Done (120)" row;
// tapping it shows the answered ones, tapping again folds them. Needs Playwright with Chromium:
//   PLAYWRIGHT_PKG=/path/to/node_modules/@playwright/test/index.mjs node test/done-list.e2e.mjs
// SHOTS=<dir> also saves screenshots for review.
import { spawn, execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_PKG || "@playwright/test");
const SERVER = join(dirname(fileURLToPath(import.meta.url)), "..", "server.mjs");
const home = mkdtempSync(join(tmpdir(), "done-list-e2e-home-"));
const env = { ...process.env, GRILL_HOME: home };
const cli = (args, input, cwd) => execFileSync(process.execPath, [SERVER, ...args], { encoding: "utf8", env, input, cwd });
const shots = process.env.SHOTS; if (shots) mkdirSync(shots, { recursive: true });
const q = (id, round, title, extra = {}) => ({ id, round, title, body: "Plain words for the phone.", rec: { option: "A", why: "Simplest." },
  options: [{ k: "A", text: "Yes, like this" }, { k: "B", text: "No, the other way" }], ...extra });

const dir = join(mkdtempSync(join(tmpdir(), "done-list-e2e-")), "shop"); mkdirSync(dir);
const session = JSON.parse(cli(["new", "--topic", "Shop page"], undefined, dir)).session;
const questions = [];
for (let i = 1; i <= 120; i++) questions.push(q("a" + i, Math.ceil(i / 10), `Answered question ${i}?`,
  i % 12 === 0 ? { status: "deferred" } : { status: "answered", answer: { kind: "accept", option: "A" } }));
for (let i = 1; i <= 7; i++) questions.push(q("o" + i, i <= 3 ? 12 : 13, `Open question ${i}?`, i === 2 ? { status: "reopened" } : {}));
cli(["patch", "--session", session], JSON.stringify({ agent: { status: "waiting" }, questions }));

const child = spawn(process.execPath, [SERVER, "serve", "--deck", "--port", "0"], { env, stdio: ["ignore", "pipe", "inherit"] });
const url = await new Promise((res) => { let b = ""; child.stdout.on("data", (d) => { b += d; const i = b.indexOf("\n"); if (i >= 0) res(JSON.parse(b.slice(0, i)).url); }); });
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
const texts = async (page, sel) => (await page.locator(sel).allTextContents()).map((x) => x.replace(/\s+/g, " ").trim());
const ok = [];
try {
  for (const [name, viewport] of [["phone", { width: 390, height: 844 }], ["desktop", { width: 1280, height: 800 }]]) {
    const page = await browser.newPage({ viewport });
    await page.goto(url);
    await page.waitForSelector("nav .item");
    assert.equal(await page.locator("nav .item").count(), 7, `${name}: only the 7 open cards show`);
    assert.deepEqual(await texts(page, "nav .item .t"), ["Open question 4?", "Open question 5?", "Open question 6?", "Open question 7?",
      "Open question 1?", "Open question 2?", "Open question 3?"], `${name}: open and reopened cards on top, newest round first`);
    assert.deepEqual(await texts(page, "nav .round"), ["Round 13 · current4", "Round 123", "▸ Done (120)"], `${name}: one Done (120) row at the bottom`);
    assert.equal(await page.textContent(".card h2"), "Open question 4?", `${name}: an open card is shown, not an answered one`);
    if (shots) await page.screenshot({ path: join(shots, `${name}-folded.png`) });

    await page.click("nav .round.done-row");
    await page.waitForFunction(() => document.querySelectorAll("nav .item").length === 127);
    assert.equal((await texts(page, "nav .round")).at(-1), "▾ Done (120)", `${name}: the row shows it is open`);
    const items = await texts(page, "nav .item .t");
    assert.deepEqual(items.slice(0, 7), ["Open question 4?", "Open question 5?", "Open question 6?", "Open question 7?",
      "Open question 1?", "Open question 2?", "Open question 3?"], `${name}: open cards stay on top`);
    assert.equal(items.slice(7).filter((t) => t.startsWith("Answered question")).length, 120, `${name}: tapping shows all 120 answered ones`);
    if (shots) { await page.locator("nav .round.done-row").scrollIntoViewIfNeeded(); await page.screenshot({ path: join(shots, `${name}-open.png`) }); }

    await page.click("nav .round.done-row");
    await page.waitForFunction(() => document.querySelectorAll("nav .item").length === 7);
    await page.close();
    ok.push(`${name}: 7 open + Done (120), opens on tap, folds again`);
  }
  console.log(`done-list e2e: passed (${ok.join("; ")})`);
} finally {
  await browser.close();
  child.kill();
}
