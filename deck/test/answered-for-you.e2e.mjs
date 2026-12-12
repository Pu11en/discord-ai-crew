// Browser check of the "answered for you" tag (q466 C): a card saved with answered_for_you: true
// shows a small yellow tag; a card without it shows none. Needs Playwright with Chromium:
//   PLAYWRIGHT_PKG=/path/to/node_modules/@playwright/test/index.mjs node test/answered-for-you.e2e.mjs
// SHOT=<file.png> also saves a phone-size screenshot of the tagged card.
import { spawn, execFileSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_PKG || "@playwright/test");
const SERVER = join(dirname(fileURLToPath(import.meta.url)), "..", "server.mjs");
const env = { ...process.env, GRILL_HOME: mkdtempSync(join(tmpdir(), "deck-afy-home-")) };
const cli = (args, input) => execFileSync(process.execPath, [SERVER, ...args], { encoding: "utf8", env, input });
const { session } = JSON.parse(cli(["new", "--topic", "Shop orders"], undefined));
const patch = (p) => cli(["patch", "--session", session], JSON.stringify(p));

const opts = [{ k: "A", text: "Send the thank-you email" }, { k: "B", text: "Skip it this time" }];
patch({ agent: { status: "waiting", handled: 0 }, questions: [
  { id: "q1", round: 1, title: "Send the usual thank-you email after each order?", body: "You picked this every time before.", options: opts, rec: { option: "A", why: "Your usual pick." },
    status: "answered", answer: { kind: "accept" }, answered_for_you: true },
  { id: "q2", round: 1, title: "Which colour for the header?", body: "Pick the one that reads best on a phone.", options: [{ k: "A", text: "Blue" }, { k: "B", text: "Green" }], rec: { option: "A", why: "Matches the logo." },
    status: "answered", answer: { kind: "option", option: "B" } },
] });

const child = spawn(process.execPath, [SERVER, "serve", "--session", session], { env, stdio: ["ignore", "pipe", "inherit"] });
const url = await new Promise((res) => { let b = ""; child.stdout.on("data", (d) => { b += d; const i = b.indexOf("\n"); if (i >= 0) res(JSON.parse(b.slice(0, i)).url); }); });
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  await page.goto(url);
  const show = async (id) => {
    if (!(await page.locator(`.item[data-q="${id}"]`).count())) await page.click(".round.done-row");
    await page.click(`.item[data-q="${id}"]`);
    await page.waitForFunction((t) => document.querySelector(".card h2")?.textContent === t, id === "q1" ? "Send the usual thank-you email after each order?" : "Which colour for the header?");
  };

  await show("q1");
  const tag = page.locator(".card .afy");
  assert.equal(await tag.count(), 1, "the marked card has one tag");
  assert.ok(await tag.isVisible(), "and it shows");
  assert.equal((await tag.textContent()).trim().toLowerCase(), "answered for you");
  const look = await tag.evaluate((el) => ({ color: getComputedStyle(el).color, bg: getComputedStyle(el).backgroundColor, h: el.getBoundingClientRect().height }));
  const [r, g, b] = look.color.match(/\d+/g).map(Number);
  assert.ok(r > b + 60 && g > b + 30, `tag text is yellow/amber (${look.color})`);
  assert.ok(look.h < 40, `tag is small (${look.h}px high)`);
  if (process.env.SHOT) await page.locator(".card").screenshot({ path: process.env.SHOT });

  await show("q2");
  assert.equal(await page.locator(".card .afy").count(), 0, "a card without the mark shows no tag");
  const where = await page.locator(".card").getByText(/answered for you/i).evaluateAll((els) => els.map((e) => e.outerHTML.slice(0, 200)));
  assert.deepEqual(where, [], "and no such words on the card");
} finally {
  await browser.close();
  child.kill();
}
console.log("answered-for-you e2e: passed (marked card shows the yellow tag, unmarked shows none)");
