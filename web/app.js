import { prepare, recommend } from "./model.js";

const $ = id => document.getElementById(id);
const get = async name => (await fetch(`data/${name}.json`)).json();

// ---- the questions -------------------------------------------------------------------------------------------------
// [fact, question, lowest, highest, unit]; a list inside belongs to the switch before it
const FIELDS = [
  ["age", "Age", 15, 60, "years"], ["num_sexual_partners", "Sexual partners so far", 1, 7, ""],
  ["first_sexual_intercourse", "Age at first intercourse", 10, 28, "years"], ["num_of_pregnancies", "Pregnancies", 0, 6, ""],
  ["smokes", "Smokes", [["smokes_years", "Years of smoking", 1, 19, "years"], ["smokes_packs_year", "Pack-years (packs a day × years)", 0.5, 9, ""]]],
  ["hormonal_contraceptives", "Has used hormonal contraception", [["hormonal_contraceptives_years", "Years of hormonal contraception", 0.5, 15, "years"]]],
  ["iud", "Has used an IUD (coil)", [["iud_years", "Years with an IUD", 0.5, 10, "years"]]],
];
const INFECTIONS = [["stds_condylomatosis", "Genital warts"], ["stds_syphilis", "Syphilis"], ["stds_hiv", "HIV"], ["stds_hpv", "HPV infection"]];
const DIAGNOSES = [["dx_hpv", "Earlier HPV diagnosis"], ["dx_cin", "Earlier cell changes (CIN)"], ["dx_cancer", "Earlier cancer diagnosis"]];
const EXAMPLES = {   // invented, one for each recommendation
  "Age 24, does not smoke": { age: 24, num_sexual_partners: 3, first_sexual_intercourse: 17, num_of_pregnancies: 2, hormonal_contraceptives: 1, hormonal_contraceptives_years: 6 },
  "Age 33, smoked for 6 years": { age: 33, num_sexual_partners: 3, first_sexual_intercourse: 17, num_of_pregnancies: 2, smokes: 1, smokes_years: 6, smokes_packs_year: 3, hormonal_contraceptives: 1, hormonal_contraceptives_years: 2 },
  "Age 50, smoked for 13 years": { age: 50, num_sexual_partners: 2, first_sexual_intercourse: 17, num_of_pregnancies: 3, smokes: 1, smokes_years: 13, smokes_packs_year: 6.5, hormonal_contraceptives: 1, hormonal_contraceptives_years: 11 },
};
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
document.querySelector(".examples").insertAdjacentHTML("beforeend", Object.keys(EXAMPLES).map(k => `<button type="button" data-example="${k}">${k}</button>`).join(""));

function fill(example) {
  for (const box of $("facts").querySelectorAll("[type=checkbox]")) box.checked = Boolean(example[box.id]);
  for (const [name, , low] of ranges) $(name).value = example[name] ?? low;
}

function readFacts(typical) {
  const f = { ...typical }, on = name => $(name).checked ? 1 : 0;
  for (const [name] of ranges) f[name] = Number($(name).value);
  for (const [name, , inside] of FIELDS) if (Array.isArray(inside)) {
    f[name] = on(name);
    if (!f[name]) for (const [years] of inside) f[years] = 0;
  }
  for (const [name] of [...INFECTIONS, ...DIAGNOSES]) f[name] = on(name);
  f.stds_number = INFECTIONS.reduce((n, [name]) => n + f[name], 0);
  f.stds = f.stds_num_diagnosis = f.stds_number ? 1 : 0;
  f.dx = DIAGNOSES.some(([name]) => f[name]) ? 1 : 0;
  return f;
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
let model;
const themeButton = $("theme"), root = document.documentElement;
const nameTheme = () => { themeButton.textContent = root.dataset.theme === "dark" ? "Light mode" : "Dark mode"; };
nameTheme();
themeButton.onclick = () => { localStorage.setItem("theme", root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark"); nameTheme(); };

try {
  const [raw, history] = await Promise.all([get("model"), get("history")]);
  model = prepare(raw);
  const update = event => {
    if (event && Number($("first_sexual_intercourse").value) > Number($("age").value))   // the first cannot come after today
      $(event.target.id === "age" ? "first_sexual_intercourse" : "age").value = event.target.value;
    for (const o of document.querySelectorAll(".field output")) o.textContent = `${$(o.htmlFor.value).value} ${o.dataset.unit}`;
    for (const n of document.querySelectorAll(".nested")) n.hidden = !$(n.dataset.for).checked;
    if (event) for (const b of document.querySelectorAll("[data-example]")) b.setAttribute("aria-pressed", false);
    const facts = readFacts(model.typical);
    showResult(recommend(model, facts), facts);
  };
  const start = name => { fill(EXAMPLES[name]); update(); for (const b of document.querySelectorAll("[data-example]")) b.setAttribute("aria-pressed", b.dataset.example === name); };
  $("facts").addEventListener("input", update);
  $("facts").addEventListener("submit", e => e.preventDefault());
  for (const b of document.querySelectorAll("[data-example]")) b.onclick = () => start(b.dataset.example);
  start(Object.keys(EXAMPLES).at(-1));

  let timer = null;
  const stop = () => { clearInterval(timer); timer = null; $("play").textContent = "Play"; };
  $("day").oninput = () => { stop(); showDay(history, Number($("day").value)); };
  $("play").onclick = () => {
    if (timer) return stop();
    let day = Number($("day").value) % days;
    $("play").textContent = "Pause";
    timer = setInterval(() => { showDay(history, ++day); if (day >= days) stop(); }, 220);
  };
  showDay(history, days);
  showDrift(history, "before");
  phone.onchange = () => { showDay(history, Number($("day").value)); showDrift(history, document.querySelector("[data-version][aria-pressed=true]").dataset.version); };
  for (const b of document.querySelectorAll("[data-version]")) b.onclick = () => showDrift(history, b.dataset.version);
  $("table").innerHTML = `<table><thead><tr><th>Day</th><th>Rows</th><th>Reported AUC</th><th>Changed, before</th><th>Changed, after</th></tr></thead><tbody>${history.before.map((r, i) => {
    const a = history.after[i], share = d => d ? d.drift === null ? "no new patients" : `${(d.drift * 100).toFixed(0)}%${d.alarm ? ", alarm" : ""}` : "";
    return `<tr><td>${i + 1}, ${dateOf(r.date)}</td><td>${r.rows}</td><td>${r.auc?.toFixed(2) ?? ""}</td><td>${share(r)}</td><td>${share(a)}</td></tr>`; }).join("")}</tbody></table>`;
} catch (error) {
  console.error(error);
  $("advice").textContent = "The models could not be loaded. Please reload the page.";
}
