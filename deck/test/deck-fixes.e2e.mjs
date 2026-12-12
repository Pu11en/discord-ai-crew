// Browser check of the Deck fixes (specs/deck-fixes) against a real `serve`:
// hidden controls by default, the canvas link, pictures on cards. Needs Playwright with Chromium:
//   PLAYWRIGHT_PKG=/path/to/node_modules/@playwright/test/index.mjs node test/deck-fixes.e2e.mjs
// SHOTS=<dir> also saves phone-size screenshots for review.
import { spawn, execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_PKG || "@playwright/test");
const SERVER = join(dirname(fileURLToPath(import.meta.url)), "..", "server.mjs");
const env = { ...process.env, GRILL_HOME: mkdtempSync(join(tmpdir(), "deck-e2e-home-")) };
const cli = (args, input) => execFileSync(process.execPath, [SERVER, ...args], { encoding: "utf8", env, input });
const { session } = JSON.parse(cli(["new", "--topic", "Deck e2e"], undefined));
const patch = (p) => cli(["patch", "--session", session], JSON.stringify(p));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const shots = process.env.SHOTS; if (shots) mkdirSync(shots, { recursive: true });

patch({ agent: { status: "waiting", handled: 0 }, questions: [
  { id: "q1", round: 1, title: "Which colour for the header?", body: "Pick the one that reads best on a phone.", options: [{ k: "A", text: "Blue" }, { k: "B", text: "Green" }], rec: { option: "A", why: "Matches the logo." } },
] });

const child = spawn(process.execPath, [SERVER, "serve", "--session", session], { env, stdio: ["ignore", "pipe", "inherit"] });
const url = await new Promise((res) => { let b = ""; child.stdout.on("data", (d) => { b += d; const i = b.indexOf("\n"); if (i >= 0) res(JSON.parse(b.slice(0, i)).url); }); });
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH });
const ok = [];
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const open = async () => { await page.goto(url); await page.waitForSelector(".card h2"); };

  // ---- 03: hidden by default ----
  await open();
  for (const sel of ["#send", "#stage-text", "#free", "#explore", "#thread-in", "#defer", "footer"]) {
    assert.equal(await page.locator(sel).isVisible().catch(() => false), false, `${sel} is hidden by default`);
  }
  assert.equal(await page.textContent(".empty-thread"), "No discussion on this question.", "no invitation to type where nothing can be sent");
  await page.click('.opt[data-opt="B"]');
  await sleep(200);
  assert.equal(await page.locator(".opt.staged").count(), 0, "tapping an option stages nothing");
  await page.keyboard.press("Control+Enter");
  await sleep(300);
  assert.equal(readFileSync(join(session, "events.jsonl"), "utf8"), "", "nothing was sent");
  if (shots) await page.screenshot({ path: join(shots, "03-controls-hidden.png") });
  cli(["ui", "--controls", "shown"]);
  await open();
  for (const sel of ["#send", "#stage-text", "#explore", "#thread-in"]) assert.ok(await page.locator(sel).isVisible(), `${sel} shows with controls "shown"`);
  await page.click('.opt[data-opt="B"]');
  assert.equal(await page.locator(".opt.staged").count(), 1, "and tapping stages again");
  cli(["ui", "--controls", "hidden"]);
  await page.evaluate(() => localStorage.clear());
  ok.push("controls hidden by default, one setting shows them");

  // ---- 04: canvas link ----
  await open();
  assert.equal(await page.locator("#canvas-link").isVisible(), false, "no canvas, no link");
  patch({ canvas: "https://excalidraw.com/#room=deck-e2e" });
  await page.waitForSelector("#canvas-link:not([hidden])");
  const link = page.locator("#canvas-link");
  assert.equal(await link.textContent(), "Canvas ↗");
  assert.equal(await link.getAttribute("href"), "https://excalidraw.com/#room=deck-e2e");
  assert.equal(await link.getAttribute("target"), "_blank");
  assert.equal(await link.getAttribute("rel"), "noopener noreferrer");
  const box = await link.boundingBox();
  assert.ok(box && box.height >= 44 && box.x + box.width <= 390, "a full-size tap target inside the phone width");
  if (shots) await page.screenshot({ path: join(shots, "04-canvas.png"), clip: { x: 0, y: 0, width: 390, height: 200 } });
  // A hand-written state.json skips patch: the page still refuses a script URL.
  const stateFile = join(session, "state.json");
  const st = JSON.parse(readFileSync(stateFile, "utf8"));
  writeFileSync(stateFile, JSON.stringify({ ...st, canvas: "javascript:alert(1)" }));
  await page.waitForSelector("#canvas-link[hidden]", { state: "attached" });
  assert.equal(await link.getAttribute("href"), null);
  writeFileSync(stateFile, JSON.stringify(st));
  ok.push("canvas link shows for http(s) only");

  // ---- 05: picture under the question text ----
  writeFileSync(join(session, "layout.svg"), '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="300" viewBox="0 0 600 300"><rect width="600" height="300" fill="#dbe7f3"/><rect x="20" y="20" width="560" height="50" fill="#2f5d8a"/><rect x="20" y="90" width="270" height="190" fill="#fff"/><rect x="310" y="90" width="270" height="190" fill="#fff"/></svg>');
  patch({ questions: [{ id: "q1", image: "layout.svg" }] });
  const img = page.locator(".card img.q-image");
  await img.waitFor();
  await page.waitForFunction(() => { const i = document.querySelector(".card img.q-image"); return i && i.complete && i.naturalWidth > 0; });
  const [bodyBox, imgBox, optsBox] = [await page.locator(".card .body").boundingBox(), await img.boundingBox(), await page.locator(".card .opts").boundingBox()];
  assert.ok(imgBox.y >= bodyBox.y + bodyBox.height && imgBox.y + imgBox.height <= optsBox.y, "the picture sits under the question text, above the options");
  assert.ok(imgBox.width <= 390 - 16, "and fits the phone width");
  if (shots) await page.screenshot({ path: join(shots, "05-picture.png") });
  patch({ questions: [{ id: "q1", image: null }] });
  await img.waitFor({ state: "detached" });
  ok.push("picture shows under the question text and fits the phone");

  // ---- 06: picture opens the drawing board (imageLink) on this computer, or a full-screen viewer that zooms by
  // itself (never the page) with a big Close button; closing leaves the Deck exactly as it was (Casey, 5 Dec 2026) ----
  patch({ questions: [{ id: "q1", image: "layout.svg" }] });
  await img.waitFor();
  assert.equal(await page.locator(".card a.q-image-link").count(), 0, "no link without imageLink");
  const scaleOf = () => page.evaluate(() => { const m = /scale\(([\d.]+)\)/.exec(document.querySelector("#zoom img").style.transform); return m ? +m[1] : 0; });
  const zoom = page.locator("#zoom img");
  const closeBtn = page.locator("#zoom .zoom-close");
  await img.click();
  await zoom.waitFor(); await page.waitForFunction(() => document.querySelector("#zoom img").style.transform);
  let zb = await zoom.boundingBox();
  assert.ok(zb.x >= 0 && zb.x + zb.width <= 390 + 0.5 && zb.y >= 0 && zb.y + zb.height <= 844 + 0.5, "the whole picture fits the screen when it opens");
  const cb = await closeBtn.boundingBox();
  assert.ok(cb.height >= 48 && cb.width >= 80, "the Close button is big");
  if (shots) await page.screenshot({ path: join(shots, "06-zoom.png") });
  await page.keyboard.press("Escape");
  await page.locator("#zoom").waitFor({ state: "detached" });
  await img.click(); await zoom.waitFor(); await closeBtn.click();
  await page.locator("#zoom").waitFor({ state: "detached" });
  await img.click(); await zoom.waitFor(); await page.mouse.click(195, 820);   // a tap beside the picture
  await page.locator("#zoom").waitFor({ state: "detached" });
  // Computer keys: Ctrl + zooms the picture, not the browser; the wheel too. The Deck's own zoom never changes.
  await img.click(); await zoom.waitFor();
  const s0 = await scaleOf();
  await page.keyboard.press("Control+Equal");
  assert.ok(await scaleOf() > s0 * 1.4, "Ctrl + zooms the picture");
  await page.mouse.move(195, 420); await page.mouse.wheel(0, 400);
  assert.ok(await scaleOf() < s0 * 1.4, "the wheel zooms the picture back out");
  await closeBtn.click(); await page.locator("#zoom").waitFor({ state: "detached" });
  assert.equal(await page.evaluate(() => document.body.style.overflow), "", "the page scrolls again after closing");
  const board = "http://localhost:3003/boards/97acbdcf419c9c232481815a?focus=onechat_*";
  // A stand-in for the drawing board on :3003, so the new tab loads without the real board running.
  const fakeBoard = (ctx) => Promise.all(["http://localhost:3003/**", "http://127.0.0.1:3003/**"].map((u) => ctx.route(u, (r) => r.fulfill({ contentType: "text/html", body: "<title>board</title>" }))));
  await fakeBoard(page.context());
  patch({ questions: [{ id: "q1", imageLink: board }] });
  const a = page.locator(".card a.q-image-link");
  await a.waitFor();
  assert.equal(await a.getAttribute("href"), board, "the Deck on 127.0.0.1 keeps a localhost board link (separate zoom already)");
  assert.equal(await a.getAttribute("target"), "_blank", "in a new tab");
  assert.equal(await a.locator("img.q-image").count(), 1, "the link wraps the picture");
  const [popup] = await Promise.all([page.waitForEvent("popup"), img.click()]);
  assert.equal(popup.url().startsWith("http://localhost:3003/boards/97acbdcf419c9c232481815a?focus=onechat_"), true, "clicking opens the board link");
  await popup.close();
  assert.equal(await page.locator("#zoom").count(), 0, "no zoom when the link opens");
  ok.push("picture links to the board with imageLink, otherwise opens a fitted viewer with a big Close (Esc, tap beside, Ctrl+/wheel zoom the picture)");

  // Desktop, Deck opened as http://localhost:... (how Casey opens it): the board link moves to 127.0.0.1 so the
  // browser keeps a separate zoom for the board and the Deck.
  const desk = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await fakeBoard(desk.context());
  await desk.goto(url.replace("127.0.0.1", "localhost")); await desk.waitForSelector(".card a.q-image-link");
  assert.equal(await desk.locator(".card a.q-image-link").getAttribute("href"), board.replace("localhost", "127.0.0.1"), "board opens on 127.0.0.1 from a localhost Deck");
  const [pop2] = await Promise.all([desk.waitForEvent("popup"), desk.locator(".card img.q-image").click()]);
  assert.ok(pop2.url().startsWith("http://127.0.0.1:3003/boards/97acbdcf419c9c232481815a?focus=onechat_"), "the new tab is the board on 127.0.0.1");
  await pop2.close();
  if (shots) await desk.screenshot({ path: join(shots, "06-desktop.png") });
  await desk.close();
  ok.push("desktop: board link opens on the other loopback name (own browser zoom)");

  // Phone (touch, as from the phone link: the localhost board link does not work there): tap opens the viewer,
  // a two-finger pinch zooms the picture and never the page, Back closes it, and the Deck is exactly as it was.
  const phoneCtx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true });
  const phone = await phoneCtx.newPage();
  await phone.goto(url.replace("127.0.0.1", "localhost"));
  await phone.waitForSelector(".card img.q-image");
  // On the phone (Tailscale address) the localhost board link does not count, so the picture has no link: the
  // same as a card without imageLink. (The live check opens the real phone address.)
  patch({ questions: [{ id: "q1", imageLink: null }] });
  await phone.waitForFunction(() => !document.querySelector(".card a.q-image-link"));
  const before = await phone.evaluate(() => ({ url: location.href, len: history.length, scale: visualViewport.scale, sy: scrollY, mainTop: document.querySelector("main")?.scrollTop }));
  await phone.locator(".card img.q-image").tap();
  await phone.locator("#zoom img").waitFor(); await phone.waitForFunction(() => document.querySelector("#zoom img").style.transform);
  const pScale = () => phone.evaluate(() => +/scale\(([\d.]+)\)/.exec(document.querySelector("#zoom img").style.transform)[1]);
  const p0 = await pScale();
  const cdp = await phoneCtx.newCDPSession(phone);
  const touch = (type, pts) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints: pts.map(([x, y], id) => ({ x, y, id })) });
  await touch("touchStart", [[170, 420], [220, 420]]);
  for (let i = 1; i <= 8; i++) await touch("touchMove", [[170 - i * 15, 420 - i * 10], [220 + i * 15, 420 + i * 10]]);
  await touch("touchEnd", []);
  await phone.waitForTimeout(150);
  const p1 = await pScale();
  assert.ok(p1 > p0 * 1.8, `pinch zooms the picture (${p0.toFixed(2)} -> ${p1.toFixed(2)})`);
  assert.equal(await phone.evaluate(() => visualViewport.scale), 1, "the page itself never zooms");
  if (shots) await phone.screenshot({ path: join(shots, "06-phone-pinched.png") });
  const pc = await phone.locator("#zoom .zoom-close").boundingBox();
  assert.ok(pc.height >= 48 && pc.y >= 0 && pc.x + pc.width <= 390, "the Close button is big and on screen while zoomed");
  await phone.locator("#zoom .zoom-close").tap();
  await phone.locator("#zoom").waitFor({ state: "detached" });
  await phone.waitForTimeout(200);
  const after = await phone.evaluate(() => ({ url: location.href, len: history.length, scale: visualViewport.scale, sy: scrollY, mainTop: document.querySelector("main")?.scrollTop }));
  assert.equal(after.url, before.url, "same page after closing");
  assert.equal(after.scale, 1, "Deck not zoomed after closing");
  assert.equal(after.sy, before.sy, "Deck scroll unchanged"); assert.equal(after.mainTop, before.mainTop, "card list scroll unchanged");
  // Phone Back closes the picture and stays on the Deck.
  await phone.locator(".card img.q-image").tap(); await phone.locator("#zoom img").waitFor();
  await phone.goBack();
  await phone.locator("#zoom").waitFor({ state: "detached" });
  assert.equal(phone.url(), before.url, "Back closes the picture and stays on the Deck");
  await phone.locator(".card h2").waitFor();
  if (shots) await phone.screenshot({ path: join(shots, "06-phone-closed.png") });
  await phoneCtx.close();
  ok.push("phone: pinch zooms only the picture, big Close and Back close it, Deck unchanged");
} finally {
  await browser.close();
  child.kill();
}
console.log(`deck-fixes e2e: passed (${ok.join("; ")})`);
