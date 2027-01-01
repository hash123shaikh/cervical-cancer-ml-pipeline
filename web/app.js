import { clean, prepare, recommend } from "./model.js";

const $ = id => document.getElementById(id);
const get = async name => (await fetch(`data/${name}.json`)).json();

// ---- the questions -------------------------------------------------------------------------------------------------
// [fact, question, lowest, highest, unit]; a list inside belongs to the switch before it
const FIELDS = [
  ["age", "Age", 13, 84, "years"], ["num_sexual_partners", "Sexual partners so far", 1, 28, ""],
  ["first_sexual_intercourse", "Age at first intercourse", 10, 32, "years"], ["num_of_pregnancies", "Pregnancies", 0, 11, ""],
  ["smokes", "Smokes", [["smokes_years", "Years of smoking", 0.5, 37, "years"], ["smokes_packs_year", "Pack-years (packs a day × years)", 0.5, 37, ""]]],
  ["hormonal_contraceptives", "Has used hormonal contraception", [["hormonal_contraceptives_years", "Years of hormonal contraception", 0.5, 30, "years"]]],
  ["iud", "Has used an IUD (coil)", [["iud_years", "Years with an IUD", 0.5, 19, "years"]]],
];
const INFECTIONS = [["stds_condylomatosis", "Genital warts"], ["stds_syphilis", "Syphilis"], ["stds_hiv", "HIV"], ["stds_hpv", "HPV infection"]];
const DIAGNOSES = [["dx_hpv", "Earlier HPV diagnosis"], ["dx_cin", "Earlier cell changes (CIN)"], ["dx_cancer", "Earlier cancer diagnosis"]];
const LABEL = {
  stds: "Any sexually transmitted disease", stds_number: "Number of such diseases", stds_total: "Total of such diseases", stds_num_diagnosis: "Number of STD diagnoses",
  stds_time_first_diagnosis: "Years since first STD diagnosis", stds_time_last_diagnosis: "Years since last STD diagnosis", dx: "Any earlier diagnosis",
  is_smoker: "Smokes", age_group: "Age group (under 25, 25 to 39, 40 and over)", contraceptive_iud: "Hormonal contraception and IUD", high_risk_stds: "HIV or HPV",
  stds_vulvo_perineal_condylomatosis: "Warts of vulva or perineum", stds_vaginal_condylomatosis: "Warts of the vagina",
};
const ranges = [];
for (const [name, text, a] of FIELDS) { LABEL[name] = text; if (Array.isArray(a)) for (const f of a) { LABEL[f[0]] = f[1]; ranges.push(f); } }
for (const [name, text] of [...INFECTIONS, ...DIAGNOSES]) LABEL[name] = text;
LABEL.smokes_packs_year = "Pack-years of smoking";
ranges.push(...FIELDS.filter(f => !Array.isArray(f[2])));

const slider = ([name, text, low, high, unit]) => `<div class="field"><label for="${name}">${text}</label><output for="${name}" data-unit="${unit}"></output>
  <input type="range" id="${name}" min="${low}" max="${high}" step="${low % 1 ? 0.5 : 1}"></div>`;
const box = ([name, text]) => `<label class="switch"><input type="checkbox" id="${name}">${text}</label>`;
$("fields").innerHTML = FIELDS.map(f => Array.isArray(f[2]) ? `${box(f)}<div class="nested" data-for="${f[0]}">${f[2].map(slider).join("")}</div>` : slider(f)).join("");
$("more").innerHTML = [...INFECTIONS, ...DIAGNOSES].map(box).join("");

// ---- the patients --------------------------------------------------------------------------------------------------
const SHORT = { low: "3 years", moderate: "12 months", high: "refer now" };
const WHICH = [["", "All patients", () => true], ["new", "New to the model", p => !p.learned], ["learned", "Model learned from", p => p.learned],
  ["positive", "Biopsy positive", p => p.biopsy], ["high", "Advice: refer now", p => p.final === "high"], ["moderate", "Advice: 12 months", p => p.final === "moderate"], ["low", "Advice: 3 years", p => p.final === "low"]];
const START = 601;   // the first patient the model has never seen
let model, people, who, now, visible = [];

function showList() {
  const text = $("find").value.trim(), order = $("sort").value, wanted = WHICH.find(w => w[0] === $("which").value)[2];
  visible = people.filter(p => wanted(p) && String(p.id).startsWith(text));
  if (order !== "id") visible.sort((a, b) => (order === "up" ? 1 : -1) * (a.score - b.score));
  $("count").textContent = visible.length ? `${visible.length} patient${visible.length > 1 ? "s" : ""}, with score and advice` : "No patient fits. Clear the number or show all patients.";
  $("list").innerHTML = visible.map(p => `<li><button type="button" data-id="${p.id}"><span>Patient ${p.id}</span><span>${p.score.toFixed(2)}</span><span class="${p.final}">${SHORT[p.final]}</span></button></li>`).join("");
  mark();
}

function mark() {   // the chosen patient, kept in view inside the list (never moving the page)
  const list = $("list"), i = visible.indexOf(who);
  list.querySelector("[aria-current]")?.removeAttribute("aria-current");
  const b = who && list.querySelector(`[data-id="${who.id}"]`);
  if (b) {
    b.setAttribute("aria-current", "true");
    const y = b.offsetTop - list.offsetTop;
    if (y < list.scrollTop || y + b.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = y - list.clientHeight / 2;
  }
  $("previous").disabled = !visible.length || i === 0;
  $("next").disabled = !visible.length || i === visible.length - 1;
  $("random").disabled = !visible.some(p => p !== who);
}

addEventListener("step", () => { if (visible.length) mark(); });   // steps.js: the list is on screen again

function step(by) {
  const i = visible.indexOf(who);
  choose(visible[i < 0 ? 0 : Math.min(visible.length - 1, Math.max(0, i + by))]);
}

function choose(p) {
  who = p;
  history.replaceState(null, "", `?patient=${p.id}${location.hash}`);
  setFacts(); mark();
}

function setFacts() {   // the patient's own answers; the typical value only where there is none
  now = Object.fromEntries(Object.entries(model.typical).map(([name, typical]) => [name, who.facts[name] ?? typical]));
  for (const box of $("facts").querySelectorAll("[type=checkbox]")) box.checked = Boolean(now[box.id]);
  $("extra").open = [...INFECTIONS, ...DIAGNOSES].some(([name]) => now[name]);
  show(false);
}

const CHILD = { smokes: ["smokes_years", "smokes_packs_year"], hormonal_contraceptives: ["hormonal_contraceptives_years"], iud: ["iud_years"] };
function change({ target }) {
  const name = target.id;
  if (target.type === "range") {
    now[name] = Number(target.value);
    if (now.first_sexual_intercourse > now.age)       // the first cannot come after today
      now[name === "age" ? "first_sexual_intercourse" : "age"] = now[name];
  } else if (target.type === "checkbox") {
    now[name] = target.checked ? 1 : 0;
    for (const years of CHILD[name] || []) now[years] = target.checked ? who.facts[years] || 1 : 0;
    if (INFECTIONS.some(f => f[0] === name)) {
      now.stds_number = Math.max(0, now.stds_number + (target.checked ? 1 : -1));
      now.stds = now.stds_number ? 1 : 0;
      now.stds_num_diagnosis = now.stds ? Math.max(1, now.stds_num_diagnosis) : 0;
    }
    now.dx = DIAGNOSES.some(([d]) => now[d]) ? 1 : name.startsWith("dx_") ? 0 : now.dx;
  } else return;
  show(true);
}

const GAP = { smokes: "smoking", hormonal_contraceptives: "hormonal contraception", iud: "IUD", stds: "infections", num_of_pregnancies: "pregnancies",
  num_sexual_partners: "partners", first_sexual_intercourse: "first intercourse" };
function show(changed) {
  for (const [name] of ranges) $(name).value = now[name];
  for (const o of document.querySelectorAll(".field output")) {
    const v = now[o.htmlFor.value], short = +v.toFixed(1) || (v ? "under 0.1" : 0);
    o.textContent = `${short} ${short === 1 ? o.dataset.unit.replace("years", "year") : o.dataset.unit}`;
  }
  for (const n of document.querySelectorAll(".nested")) n.hidden = !now[n.dataset.for];
  const gaps = Object.keys(GAP).filter(n => who.facts[n] === null).map(n => GAP[n]);
  const held = ranges.filter(([n]) => now[n] > model.caps[n] + .01).map(([n, text]) => `${text.replace(/ \(.*/, "").toLowerCase()} as ${+model.caps[n].toFixed(1)}`);
  $("who").innerHTML = `<strong>Patient ${who.id}</strong>${changed ? ", facts changed by you" : who.learned ? ". The model learned from this patient." : ". New to the model."}`;
  $("gaps").textContent = (gaps.length ? `Not answered: ${gaps.join(", ")}. The pipeline uses the typical value there. ` : "") + (held.length ? `Very high values are limited: the models count ${held.join(", ")}.` : "");
  $("truth").innerHTML = changed ? "The biopsy result belongs to the patient's own facts, so it is not shown now."
    : `This patient's real biopsy was <strong>${who.biopsy ? "positive" : "negative"}</strong>. ${who.learned ? "The model saw this result while learning, so its answer looks better here than for someone new." : "The model has never seen this result."}`;
  $("reset").disabled = !changed;
  const facts = clean(model, now);
  showResult(recommend(model, facts), facts);
}

// ---- the answer ----------------------------------------------------------------------------------------------------
const YESNO = new Set([...FIELDS.filter(f => Array.isArray(f[2])), ...INFECTIONS, ...DIAGNOSES].map(f => f[0]).concat("stds", "dx", "is_smoker", "contraceptive_iud", "high_risk_stds"));
const say = (name, value) => name === "age_group" ? LABEL[name] : `${LABEL[name] || name.replace(/^stds_/, "").replaceAll("_", " ")}: ${YESNO.has(name) ? (value ? "yes" : "no") : +value.toFixed(1)}`;

function showResult(r, facts) {
  const p = r.probability.toFixed(2);
  $("advice").textContent = r.advice; $("advice").className = r.final;
  $("why").textContent = r.risk === r.group ? `Both models say ${r.group} risk.`
    : r.final === r.risk ? `The group has ${r.group} risk, but this patient's own score is ${r.risk}. The more urgent answer wins.`
    : `This patient's own score is ${r.risk}, but the group has ${r.group} risk. The more urgent answer wins.`;
  $("mini").textContent = `${r.advice} (score ${p})`; $("mini").className = r.final;
  const x = 10 + 480 * r.probability;
  $("gauge").innerHTML = `<svg viewBox="0 0 500 64" role="img" aria-label="Model score ${p}: ${r.risk}">
    <rect x="10" y="26" width="142" height="8" rx="4" fill="var(--low)"/><rect x="156" y="26" width="140" height="8" fill="var(--moderate)"/><rect x="300" y="26" width="190" height="8" rx="4" fill="var(--high)"/>
    <text x="81" y="54" text-anchor="middle">routine</text><text x="154" y="54" text-anchor="middle">0.3</text><text x="226" y="54" text-anchor="middle">early</text><text x="298" y="54" text-anchor="middle">0.6</text><text x="395" y="54" text-anchor="middle">refer now</text>
    <circle cx="${x}" cy="30" r="9" fill="var(--ink)" stroke="var(--page)" stroke-width="2"/><text class="strong" x="${Math.min(476, Math.max(24, x))}" y="15" text-anchor="middle" style="font-size:16px">${p}</text></svg>`;
  const top = r.reasons.slice(0, 5), widest = Math.max(1, Math.abs(top[0].value));
  $("reasons").innerHTML = top.map(({ feature, value }) => `<div class="reason"><span>${say(feature, facts[feature] ?? 0)}</span>
    <span class="bar" title="SHAP value ${value.toFixed(2)}"><i class="${value > 0 ? "up" : "down"}" style="width:${50 * Math.abs(value) / widest}%"></i></span></div>`).join("");
  showFusion(r, p);
}

function showFusion(r, p) {
  const [low, high] = ["low", "high"].map(n => r.distances[model.groups.names.indexOf(n)]);
  const share = low / (low + high);
  $("fusion").innerHTML = `<div class="fusion">
    <div style="--c:var(--person)"><h3>XGBoost looks at the person</h3><p class="big ${r.risk}">${p}, ${r.risk} risk</p><p>200 small decision trees each add a little to the score. Under 0.3 is low, 0.6 or more is high.</p></div>
    <div style="--c:var(--group)"><h3>K-means looks at the group</h3><p class="big ${r.group}">Nearer to the ${r.group}-risk group</p>
      <svg viewBox="0 0 300 52" role="img" aria-label="Distance to the low-risk group ${low.toFixed(1)}, to the high-risk group ${high.toFixed(1)}">
      <line x1="10" x2="290" y1="16" y2="16" stroke="var(--line)" stroke-width="2"/><line x1="150" x2="150" y1="9" y2="23" stroke="var(--rest)"/><circle cx="10" cy="16" r="7" fill="var(--low)"/><circle cx="290" cy="16" r="7" fill="var(--high)"/>
      <circle cx="${10 + 280 * share}" cy="16" r="7" fill="var(--group)" stroke="var(--page)" stroke-width="2"/><text x="3" y="44">low-risk group</text><text x="297" y="44" text-anchor="end">high-risk group</text></svg>
      <p>The two groups were found without looking at the biopsy. Of the 600 patients, 5.3% in one group and 12.5% in the other had a positive biopsy.</p></div>
    <div style="--c:var(--ink)"><h3>The more urgent one wins</h3><p class="big ${r.final}">${r.advice}</p><p>A low score cannot cancel a high-risk group, and a low-risk group cannot cancel a high score. Missing a sick patient is worse than one extra visit.</p></div></div>`;
}

// ---- the daily history ---------------------------------------------------------------------------------------------
const phone = matchMedia("(max-width: 700px)"), days = 43;
const X = day => 50 + (day - 1) * (phone.matches ? 7.2 : 15.7), wide = () => phone.matches ? 472 : 860;
const dateOf = d => new Date(d + "T00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const dayAxis = y => [1, 10, 19, 28, 43].map(d => `<text x="${X(d)}" y="${y}" text-anchor="middle">${d === 1 ? "day 1" : d}</text>`).join("");

function showDay(h, day) {
  const Y = v => 230 - (v - 0.45) * 440, seen = h.before.slice(0, day), dots = seen.map((r, i) => [i + 1, r.auc]).filter(d => d[1]);
  const now = seen.at(-1), last = dots.at(-1), again = Math.max(0, now.rows - 858), [a, b] = h.honest.interval;
  $("day").value = day; $("day-number").textContent = day;
  $("day").setAttribute("aria-valuetext", `Day ${day}, ${dateOf(now.date)}`);
  $("day-text").textContent = `${dateOf(now.date)}: ${now.rows.toLocaleString("en")} rows${again ? `, ${again} of them patients it already knew` : ", and the stream has not repeated yet"}. ` +
    (last ? `The latest score the service reported is ${last[1].toFixed(2)}.` : "XGBoost has not been retrained yet.") + (again && last && last[1] > .7 ? " Some patients are now both learned from and tested on." : "");
  $("score-chart").innerHTML = `<svg viewBox="0 0 ${wide()} 270" role="img" aria-label="Reported score by day, next to the honest score of 0.60">
    ${day > 18 ? `<rect x="${X(18.5)}" y="14" width="${X(day + .5) - X(18.5)}" height="216" fill="var(--sunk)"/><text x="${X(18.5) + 8}" y="32">same patients again</text>` : ""}
    <rect x="${X(.5)}" y="${Y(b)}" width="${X(43.5) - X(.5)}" height="${Y(a) - Y(b)}" fill="var(--band)"/>
    ${[.5, .6, .7, .8, .9].map(v => `<text x="32" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`).join("")}
    <line x1="${X(.5)}" x2="${X(43.5)}" y1="230" y2="230" stroke="var(--rest)"/>${dayAxis(252)}
    <line x1="${X(.5)}" x2="${X(43.5)}" y1="${Y(h.honest.auc)}" y2="${Y(h.honest.auc)}" stroke="var(--person)" stroke-width="2"/>
    <text class="strong" x="${X(43.5) + 10}" y="${Y(h.honest.auc)}">0.60, each</text><text x="${X(43.5) + 10}" y="${Y(h.honest.auc) + 17}">patient once</text>
    <polyline points="${dots.map(([d, v]) => `${X(d)},${Y(v)}`).join(" ")}" fill="none" stroke="var(--high)" stroke-width="2"/>
    ${dots.map(([d, v]) => `<circle cx="${X(d)}" cy="${Y(v)}" r="5" fill="var(--high)" stroke="var(--page)" stroke-width="2"><title>Day ${d}: ${v.toFixed(2)}</title></circle>`).join("")}
    ${last ? `<text class="strong" x="${X(last[0]) + 10}" y="${Y(last[1]) - 9}">${last[1].toFixed(2)} reported</text>` : ""}</svg>`;
}

function showDrift(h, version) {
  const rows = h[version], Y = v => 200 - v * 270, before = version === "before";
  $("drift-text").textContent = before
    ? "Alarms on 13 of 43 days. After the reference passed 1,000 rows, the tool changed its test and raised an alarm every day, although the patients were the same."
    : "No alarms. The check now uses one fixed test and the newest 105 patients instead of 15. After day 18 there are no new patients, so the service stops instead of starting again.";
  $("drift-chart").innerHTML = `<svg viewBox="0 0 ${wide()} 240" role="img" aria-label="Share of changed features by day, ${before ? "before" : "after"} the fixes">
    ${[0, .2, .4, .6].map(v => `<text x="32" y="${Y(v) + 4}" text-anchor="end">${v * 100}%</text>`).join("")}
    ${rows.map((r, i) => r.drift === null ? "" : `<rect x="${X(i + 1) - (phone.matches ? 2.7 : 5.5)}" y="${Y(r.drift)}" width="${phone.matches ? 5.4 : 11}" height="${200 - Y(r.drift)}" rx="2" fill="var(--${r.alarm ? "high" : "rest"})"><title>Day ${i + 1}: ${(r.drift * 100).toFixed(0)}%${r.alarm ? ", alarm" : ""}</title></rect>`).join("")}
    <line x1="${X(.5)}" x2="${X(43.5)}" y1="200" y2="200" stroke="var(--rest)"/>${dayAxis(222)}
    <line x1="${X(.5)}" x2="${X(43.5)}" y1="${Y(.15)}" y2="${Y(.15)}" stroke="var(--ink)" stroke-dasharray="5 4"/><text x="${X(43.5) + 10}" y="${Y(.15)}">alarm</text><text x="${X(43.5) + 10}" y="${Y(.15) + 17}">above 15%</text>
    ${before ? `<text x="${X(34.5)}" y="${Y(.64)}" text-anchor="end">reference passes 1,000 rows</text>` : `<text x="${X(20)}" y="${Y(.03)}">no new patients</text>`}</svg>`;
  for (const b of document.querySelectorAll("[data-version]")) b.setAttribute("aria-pressed", b.dataset.version === version);
}

// ---- start ---------------------------------------------------------------------------------------------------------
const themeButton = $("theme"), root = document.documentElement;
const nameTheme = () => { themeButton.textContent = root.dataset.theme === "dark" ? "Light mode" : "Dark mode"; };
nameTheme();
themeButton.onclick = () => { localStorage.setItem("theme", root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark"); nameTheme(); };

try {
  const [raw, daily, data] = await Promise.all(["model", "history", "patients"].map(get));
  model = prepare(raw);
  people = data.rows.map((row, i) => {
    const facts = Object.fromEntries(data.facts.map((name, k) => [name, row[k]])), r = recommend(model, clean(model, facts), false);
    return { id: i + 1, facts, biopsy: data.biopsy[i], learned: i < data.learned, score: r.probability, final: r.final };
  });
  $("which").innerHTML = WHICH.map(([key, name, wanted]) => `<option value="${key}">${name} (${people.filter(wanted).length})</option>`).join("");
  $("which").onchange = $("sort").onchange = $("find").oninput = showList;
  $("find").onkeydown = e => { if (e.key === "Enter" && visible.length) choose(visible.find(p => String(p.id) === e.target.value.trim()) || visible[0]); };
  $("list").onclick = e => { const b = e.target.closest("button"); if (b) choose(people[b.dataset.id - 1]); };
  $("list").onkeydown = e => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault(); step(e.key === "ArrowDown" ? 1 : -1);
    $("list").querySelector("[aria-current]")?.focus({ preventScroll: true });
  };
  $("previous").onclick = () => step(-1);
  $("next").onclick = () => step(1);
  $("random").onclick = () => { const others = visible.filter(p => p !== who); choose(others[Math.floor(Math.random() * others.length)]); };
  $("reset").onclick = setFacts;
  $("facts").addEventListener("input", change);
  $("facts").addEventListener("submit", e => e.preventDefault());
  who = people[new URLSearchParams(location.search).get("patient") - 1] || people[START - 1];
  showList(); choose(who);

  let timer = null;
  const stop = () => { clearInterval(timer); timer = null; $("play").textContent = "Play"; };
  $("day").oninput = () => { stop(); showDay(daily, Number($("day").value)); };
  $("play").onclick = () => {
    if (timer) return stop();
    let day = Number($("day").value) % days;
    $("play").textContent = "Pause";
    timer = setInterval(() => { showDay(daily, ++day); if (day >= days) stop(); }, 220);
  };
  showDay(daily, days);
  showDrift(daily, "before");
  phone.onchange = () => { showDay(daily, Number($("day").value)); showDrift(daily, document.querySelector("[data-version][aria-pressed=true]").dataset.version); };
  for (const b of document.querySelectorAll("[data-version]")) b.onclick = () => showDrift(daily, b.dataset.version);
  $("table").innerHTML = `<table><thead><tr><th>Day</th><th>Rows</th><th>Reported AUC</th><th>Changed, before</th><th>Changed, after</th></tr></thead><tbody>${daily.before.map((r, i) => {
    const a = daily.after[i], share = d => d ? d.drift === null ? "no new patients" : `${(d.drift * 100).toFixed(0)}%${d.alarm ? ", alarm" : ""}` : "";
    return `<tr><td>${i + 1}, ${dateOf(r.date)}</td><td>${r.rows}</td><td>${r.auc?.toFixed(2) ?? ""}</td><td>${share(r)}</td><td>${share(a)}</td></tr>`; }).join("")}</tbody></table>`;
} catch (error) {
  console.error(error);
  $("advice").textContent = "The models could not be loaded. Please reload the page.";
}
