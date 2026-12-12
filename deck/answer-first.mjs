// Answer first: one Deck tab that mixes every project's open cards, most urgent first (The owner, 7 Dec 2026:
// "rank them on the scale of importance to answer them"). Plain functions, no I/O, so tests can feed
// cards and a clock.
//
// Order (The owner may change it later):
//   1. soon   - tied to something happening soonest: today's or tomorrow's meeting, read from the card's
//               own words (a date like "Dec 7", or today's / tomorrow's weekday name, plus a time like
//               "9:30 am"). Soonest first.
//   2. blocks - holds up running work, a client, money or going live.
//   3. rest   - everything else, oldest first.
//   0. first  - above all of these: cards the agent marked "first": N (most important now; 9 Dec).
// Within a group, question cards come before fact cards (a fact card has one choice or is "Skim").
//
// Cards carry no date of their own, so words like "today" or "tonight" are not trusted (a card from
// last week says "today" too). A weekday name or a written date is.

const DAYS = ["sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"];
const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const MONTH_RE = "(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)";
const DAY_MS = 86_400_000;

const startOfDay = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate());
const isFact = (q) => q.level === "skim" || !Array.isArray(q.options) || q.options.length <= 1;
const idNum = (q) => { const m = /(\d+)/.exec(String(q.label ?? q.id)); return m ? Number(m[1]) : Infinity; };
const textOf = (q) => `${q.title || ""}\n${q.body || ""}`;

// Days (0 = today, 1 = tomorrow) this card names. Past or far-off dates are dropped.
export function daysNamed(text, now) {
  const today = startOfDay(now), out = new Set();
  const consider = (d) => { const off = Math.round((startOfDay(d) - today) / DAY_MS); if (off === 0 || off === 1) out.add(off); };
  let rest = text;
  // Written dates: "Dec 7", "December 7th", "7 December", "Monday, Dec 7" (the weekday then goes with it).
  const dated = [
    new RegExp(`\\b(?:(${DAYS.join("|")}),?\\s+)?${MONTH_RE}\\.?\\s+(\\d{1,2})(?:st|nd|rd|th)?(?!\\d|:)(?:,?\\s+(\\d{4}))?`, "gi"),
    new RegExp(`\\b(?:(${DAYS.join("|")}),?\\s+)?(\\d{1,2})(?:st|nd|rd|th)?\\s+${MONTH_RE}\\b\\.?(?:,?\\s+(\\d{4}))?`, "gi"),
  ];
  dated.forEach((re, i) => {
    rest = rest.replace(re, (m, _wd, a, b, y) => {
      const [mon, day] = i === 0 ? [a, b] : [b, a];
      const mi = MONTHS.indexOf(mon.slice(0, 3).toLowerCase());
      if (mi >= 0) consider(new Date(y ? Number(y) : now.getFullYear(), mi, Number(day)));
      return " ";
    });
  });
  // Today's and tomorrow's weekday names, unless they look back ("since Tuesday", "last Monday").
  for (const off of [0, 1]) {
    const name = DAYS[(now.getDay() + off) % 7];
    const re = new RegExp(`(\\b(?:since|last|past)\\s+)?\\b${name}(?:'s)?\\b`, "gi");
    for (const m of rest.matchAll(re)) if (!m[1]) out.add(off);
  }
  return [...out];
}

// Times of day on this card, in minutes after midnight: "9:30 am", "1 pm", "13:00", "9:30".
export function timesNamed(text) {
  const out = [];
  for (const m of text.matchAll(/\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)(?![a-z])/gi)) {
    let h = Number(m[1]); const min = Number(m[2] || 0), pm = /^p/i.test(m[3]);
    if (h < 1 || h > 12 || min > 59) continue;
    if (h === 12) h = 0;
    out.push((h + (pm ? 12 : 0)) * 60 + min);
  }
  for (const m of text.replace(/\b\d{1,2}:\d{2}\s*(a\.?m\.?|p\.?m\.?)(?![a-z])/gi, " ").matchAll(/\b(\d{1,2}):(\d{2})\b/g)) {
    const h = Number(m[1]), min = Number(m[2]);
    if (h <= 23 && min <= 59) out.push(h * 60 + min);
  }
  return out;
}

const BLOCKS = [
  [/\bclients?\b|\bcustomer|\bmeeting\b|\boffer\b|\bpitch\b/i, "A client is waiting on this"],
  [/\$|\bmoney\b|\bprice\b|\bpay(s|ing|ment)?\b|\bpaid\b|\bcontract\b|\binvoice|\bdeal\b|\bplan should we pay/i, "Money is on the line"],
  [/\bgo(es|ing)? live\b|\bgo-live\b|\bpublish|\blaunch|\bsend\b|\bgo(es)? out\b/i, "Something goes out or goes live after this"],
  [/\bbuild\b|\bblock|\bwaiting on\b|\bholds? up\b|\bstuck\b|\bbefore anything\b/i, "Work in progress waits on this"],
];

// A title about "the meeting" belongs to its project's meeting (not "books a meeting", any meeting).
const MEETING = /\b(the|this|that|your|our)\s+(\d+[- ]minute\s+)?(meeting|call)\b|(?<!\ba\s)\b(meeting|call) with\b/i;

const fmtTime = (min) => {
  const h = Math.floor(min / 60), m = min % 60, h12 = h % 12 || 12;
  return `${h12}${m ? ":" + String(m).padStart(2, "0") : ""} ${h < 12 ? "am" : "pm"}`;
};

// cards: [{ ...card, project: "<key>", projectName, crew }] (open cards only). Returns the same cards,
// ranked, each with tier ("soon" | "blocks" | "rest"), why (one plain line) and, for soon, due (ms).
export function rankCards(cards, now = new Date()) {
  const facts = cards.map((q) => {
    const text = textOf(q);
    return { q, days: daysNamed(text, now), times: timesNamed(text) };
  });
  // Each project's main time per day: the time its cards name most often next to that day.
  const mainTime = new Map(); // "<project>|<day>" -> minutes
  const counts = new Map();
  for (const f of facts) for (const d of f.days) for (const t of new Set(f.times)) {
    const k = `${f.q.project}|${d}`; if (!counts.has(k)) counts.set(k, new Map());
    const c = counts.get(k); c.set(t, (c.get(t) || 0) + 1);
  }
  for (const [k, c] of counts) mainTime.set(k, [...c].sort((a, b) => b[1] - a[1] || a[0] - b[0])[0][0]);
  const today = startOfDay(now).getTime();
  const ranked = facts.map(({ q, days, times }) => {
    let day = null, time = null;
    if (days.length) {
      day = Math.min(...days);
      const main = mainTime.get(`${q.project}|${day}`);
      time = times.length ? (times.includes(main) ? main : Math.min(...times)) : main ?? null;
    } else if (times.length) {
      // A time with no day ("the 1 pm meeting with Sam") counts when its project has that time on a day.
      for (const d of [0, 1]) { const main = mainTime.get(`${q.project}|${d}`); if (main != null && times.includes(main)) { day = d; time = main; break; } }
    } else if (MEETING.test(q.title || "")) {
      // "Before the meeting, what should I dig up for Sam?": the meeting is the project's meeting that day.
      for (const d of [0, 1]) { const main = mainTime.get(`${q.project}|${d}`); if (main != null) { day = d; time = main; break; } }
    }
    const fact = isFact(q);
    // A meeting more than an hour gone is no longer "soon": its cards fall to the groups below.
    if (day != null && today + day * DAY_MS + (time != null ? time + 60 : 24 * 60) * 60_000 < now.getTime()) day = null;
    // A card the agent marked "first": N (The owner, 9 Dec: "the answer first cards I want those to be the
    // ones that are most important") goes above everything, lowest N first.
    if (Number.isFinite(q.first)) return { ...q, tier: "first", due: q.first, why: q.firstWhy || "Most important right now" };
    if (day != null) {
      const when = `${day === 0 ? "Today" : "Tomorrow"}${time != null ? ", " + fmtTime(time) : ""}`;
      const due = today + day * DAY_MS + (time != null ? time : 24 * 60 - 1) * 60_000;
      return { ...q, tier: "soon", due, why: fact ? `${when}: read before then` : `${when}: answer before then` };
    }
    const hit = BLOCKS.find(([re]) => re.test(`${q.title || ""}\n${q.levelReason || ""}`));
    if (hit) return { ...q, tier: "blocks", why: hit[1] };
    return { ...q, tier: "rest", why: fact ? "Just facts to read, no rush" : "No rush found, waiting longest first" };
  });
  const TIER = { first: -1, soon: 0, blocks: 1, rest: 2 };
  return ranked.sort((a, b) => TIER[a.tier] - TIER[b.tier] || (a.due ?? 0) - (b.due ?? 0)
    || isFact(a) - isFact(b) || idNum(a) - idNum(b) || String(a.project).localeCompare(String(b.project)));
}
