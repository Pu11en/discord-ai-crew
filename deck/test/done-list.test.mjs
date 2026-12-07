// Casey (4 Dec, "answered cards fold away"): on each Deck tab, answered and deferred cards fold into one
// collapsed "Done (N)" row at the bottom; open and reopened cards stay on top. This pulls the page's own
// fold code out of page.html (between the done-list markers) and runs it, so the test checks what ships.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const pageHtml = fs.readFileSync(path.join(here, "..", "page.html"), "utf8");

function loadFold() {
  const begin = pageHtml.indexOf("// ---- done-list BEGIN ----");
  const end = pageHtml.indexOf("// ---- done-list END ----");
  assert.ok(begin !== -1 && end > begin, "done-list markers missing in page.html");
  const sandbox = {};
  vm.createContext(sandbox);
  vm.runInContext(`${pageHtml.slice(begin, end)}; globalThis.__fold = { foldDone, doneLabel };`, sandbox);
  return sandbox.__fold;
}
const { foldDone, doneLabel } = loadFold();

// rounds() shape: [round, cards, session], oldest first.
const card = (id, status) => ({ id, status });
const isDone = (q) => q.status === "answered" || q.status === "deferred";

test("120 answered and 7 open: only the 7 show, plus one Done (120) row at the bottom", () => {
  const all = [];
  let n = 0;
  for (let r = 1; r <= 12; r++) all.push([r, Array.from({ length: 10 }, () => card("a" + n++, n % 9 ? "answered" : "deferred")), 0]);
  all.push([13, [card("o1", "open"), card("o2", "reopened"), card("o3", "open")], 0]);
  all.push([14, [card("o4", "open"), card("o5", "open"), card("o6", "open"), card("o7", "reopened")], 0]);
  const { groups, done } = foldDone(all, isDone);
  assert.equal(done.length, 120, "every answered or deferred card is in the Done list");
  assert.deepEqual(groups.map(([r]) => r), [14, 13], "only rounds with open cards show, newest on top");
  assert.deepEqual(groups.flatMap(([, list]) => list.map((q) => q.id)), ["o4", "o5", "o6", "o7", "o1", "o2", "o3"], "the 7 open cards, as before");
  assert.equal(doneLabel(done.length), "Done (120)");
});

test("a round mixing open and answered keeps only its open cards on top", () => {
  const { groups, done } = foldDone([[1, [card("q1", "answered"), card("q2", "open"), card("q3", "deferred")], 0]], isDone);
  assert.deepEqual(groups.map(([r, list]) => [r, list.map((q) => q.id)]), [[1, ["q2"]]]);
  assert.deepEqual(done.map((q) => q.id), ["q1", "q3"]);
});

test("nothing answered: no Done list", () => {
  const { groups, done } = foldDone([[1, [card("q1", "open")], 0]], isDone);
  assert.equal(done.length, 0);
  assert.equal(groups.length, 1);
});

test("everything answered: no open rounds, all in Done", () => {
  const { groups, done } = foldDone([[1, [card("q1", "answered")], 0], [2, [card("q2", "deferred")], 1]], isDone);
  assert.equal(groups.length, 0);
  assert.equal(done.length, 2);
  assert.equal(doneLabel(1), "Done (1)");
});
