// Casey, 9 Dec: on each project tab the easy cards (Skim, and info cards whose only choice is "Got it") come
// first in one quick list, title and my pick on one line each, the big ones below (q655 E); cards marked
// "first": N stay above everything (b248146); one line of their answer words tops every tab (q656 A); an answer
// he is only trying shows a small "Trying" tag (q653 A): the card marked trying: true, as the bot's trying writer
// (discord-ai-crew trying_cards.mark_fields) patches it, or answer.trying: true.
// This pulls the page's own code out of page.html (between the quick-list markers) and runs it, so the test
// checks what ships. The browser check is test/quick-list.e2e.mjs.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import { esc, md } from "../markdown.mjs";
import { rankCards } from "../answer-first.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const pageHtml = fs.readFileSync(path.join(here, "..", "page.html"), "utf8");

function loadQuick() {
  const begin = pageHtml.indexOf("// ---- quick-list BEGIN ----");
  const end = pageHtml.indexOf("// ---- quick-list END ----");
  assert.ok(begin !== -1 && end > begin, "quick-list markers missing in page.html");
  const sandbox = { esc, md };
  vm.createContext(sandbox);
  vm.runInContext(`${pageHtml.slice(begin, end)}; globalThis.__q = { ANSWER_WORDS, answerWordsHtml, isQuickCard, splitQuick, pickHtml, tryingTag };`, sandbox);
  return sandbox.__q;
}
const { ANSWER_WORDS, answerWordsHtml, isQuickCard, splitQuick, pickHtml, tryingTag } = loadQuick();

const two = [{ k: "A", text: "Yes, like this" }, { k: "B", text: "No, the other way" }];
const card = (id, level, extra = {}) => ({ id, label: id, round: 1, title: `Card ${id}`, status: "open", level, levelReason: "r",
  options: two, rec: { option: "A", why: "w" }, ...extra });
const gotIt = (id, extra = {}) => ({ id, label: id, round: 1, title: `Info ${id}`, status: "open", options: [{ k: "A", text: "Got it." }], rec: { option: "A", why: "w" }, ...extra });
const ids = (list) => list.map((q) => q.id);
const textOf = (html) => html.replace(/<[^>]*>/g, "").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, "&");

test("3 skim and 2 careful cards: the 3 skim go in the quick list (number order), the careful ones stay below", () => {
  const open = [card("q14", "careful"), card("q12", "skim"), card("q15", "careful"), card("q11", "skim"), card("q13", "skim")];
  const { first, quick } = splitQuick(open);
  assert.deepEqual(ids(first), [], "nothing is marked first");
  assert.deepEqual(ids(quick), ["q11", "q12", "q13"], "the skim cards, lowest number first so he can say them in order");
  assert.deepEqual(ids(open.filter((q) => !quick.includes(q))), ["q14", "q15"], "the careful cards are not in the quick list");
});

test("a card marked first: N goes above the quick list, lowest N first, even a skim one", () => {
  const open = [card("q11", "skim"), card("q12", "skim", { first: 2 }), card("q13", "skim"), card("q14", "careful", { first: 1 }), card("q15", "careful")];
  const { first, quick } = splitQuick(open);
  assert.deepEqual(ids(first), ["q14", "q12"], "first: 1 on top, then first: 2");
  assert.deepEqual(ids(quick), ["q11", "q13"], "a skim card marked first leaves the quick list");
});

test("the first group's order is the Answer first tab's own first: N order (answer-first.mjs)", () => {
  const open = [card("q21", "careful", { first: 3 }), card("q22", "skim", { first: 1 }), card("q23", "check", { first: 1 }),
    card("q24", "yours", { first: 2 }), card("q25", "check"), gotIt("q26", { first: 3 })];
  const ranked = rankCards(open.map((q) => ({ ...q, project: "shop" })), new Date(2026, 11, 9, 12, 0));
  assert.deepEqual(ids(splitQuick(open).first), ids(ranked.filter((q) => q.tier === "first")), "same cards, same order");
});

test("info cards whose only choice is 'Got it' join the quick list; other cards do not", () => {
  assert.equal(isQuickCard(gotIt("q1")), true, "Got it. (no level)");
  assert.equal(isQuickCard(gotIt("q2", { options: [{ k: "A", text: "got it!" }] })), true, "any case, trailing ! or .");
  assert.equal(isQuickCard(card("q3", "skim")), true, "a Skim card");
  for (const level of ["careful", "yours", "check", undefined]) assert.equal(isQuickCard(card("q4", level)), false, `level ${level}`);
  assert.equal(isQuickCard(card("q5", undefined, { options: [{ k: "A", text: "Do it" }] })), false, "one choice that is not Got it");
  assert.equal(isQuickCard(card("q6", undefined, { options: [] })), false, "no choices (a written answer)");
});

test("my pick: the recommended letter and its words (bold first words still bold); info cards just say Got it", () => {
  const one = pickHtml(card("q1", "skim", { options: [{ k: "A", text: "**Pings** on, like today" }, { k: "B", text: "Off" }] }));
  assert.match(one, /<strong>Pings<\/strong>/, "bold first word renders");
  assert.equal(textOf(one), "My pick: A · Pings on, like today");
  assert.equal(textOf(pickHtml(card("q2", "skim", { multi: true, rec: { options: ["A", "B"], why: "w" } }))), "My pick: A + B");
  assert.equal(textOf(pickHtml(card("q3", "skim", { options: [], rec: { text: "Call it Shop", why: "w" } }))), "My pick: Call it Shop");
  assert.equal(textOf(pickHtml(gotIt("q4"))), "Got it.");
  assert.equal(pickHtml(card("q5", "skim", { rec: { why: "no pick" } })), "", "no pick: nothing shown");
  assert.equal(textOf(pickHtml(card("q6", "skim", { title: "<b>", options: [{ k: "A", text: "<img src=x onerror=alert(1)>" }] }))), "My pick: A · <img src=x onerror=alert(1)>", "words are escaped, never run");
});

test("the answer-words line is the fixed plain text, once, with the placeholders shown softer", () => {
  assert.equal(ANSWER_WORDS, "Say: <number> yes · <number>, <bold word> · yes except <numbers> · explain / show me / skip / your call <number> · add trying to try it");
  const html = answerWordsHtml();
  assert.equal(textOf(html), ANSWER_WORDS, "reads exactly the fixed text");
  assert.equal((html.match(/class="answer-words"/g) || []).length, 1, "one line");
  assert.equal((html.match(/<span class="ph">/g) || []).length, 5, "the five placeholders are marked so they read softer");
  assert.doesNotMatch(html, /<number>|<bold word>/, "angle brackets are escaped, not tags");
});

test("a card marked trying: true (how the bot saves '627 A, trying') shows a small Trying tag", () => {
  // The bot's writer patches the card itself: {"id": card, "trying": true, "come_back": "<date>"}.
  const tag = tryingTag({ status: "answered", answer: { kind: "option", option: "A" }, trying: true, come_back: "2026-12-12" });
  assert.match(tag, /class="imp check trying"/, "the Answered for you tag's style, its own word");
  assert.equal(textOf(tag), "Trying");
});

test("an answer with trying: true shows a small Trying tag too; other cards show none", () => {
  const tag = tryingTag({ status: "answered", answer: { kind: "option", option: "A", trying: true } });
  assert.match(tag, /class="imp check trying"/, "the Answered for you tag's style, its own word");
  assert.equal(textOf(tag), "Trying");
  for (const q of [{ status: "answered", answer: { kind: "accept" } }, { status: "answered", answer: { kind: "accept", trying: false } },
    { status: "answered", answer: { kind: "accept" }, trying: false }, { status: "answered", answer: { kind: "accept" }, trying: "yes" },
    { status: "reopened", come_back: "2026-12-12" },
    { status: "answered", answer: { kind: "accept", trying: "yes" } }, { status: "open" }, { status: "answered", answered_for_you: true, answer: { kind: "accept" } }])
    assert.equal(tryingTag(q), "", JSON.stringify(q));
});

test("page.html uses these: the nav splits a project tab, every tab gets the line, the card shows the tag", () => {
  const nav = pageHtml.slice(pageHtml.indexOf("function renderNav()"), pageHtml.indexOf("function renderRanked("));
  assert.match(nav, /answerWordsHtml\(\)/, "renderNav adds the answer-words line");
  assert.ok(nav.indexOf("answerWordsHtml()") < nav.indexOf("if (S.ranked) return renderRanked(nav)"), "before the Answer first branch, so that tab gets it too");
  assert.match(nav, /splitQuick\(/, "renderNav splits the open cards");
  const main = pageHtml.slice(pageHtml.indexOf("function renderMain()"), pageHtml.indexOf("function renderAside()"));
  assert.match(main, /tryingTag\(q\)/, "the card shows the Trying tag");
});
