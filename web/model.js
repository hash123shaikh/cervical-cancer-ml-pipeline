// The pipeline's decision, in the browser. Same steps as src/features, src/inference, src/clustering and src/serving/api.py.
// tests/test_web.py checks that the answers are the same as in Python.

const INFECTIONS = ["condylomatosis", "cervical_condylomatosis", "vaginal_condylomatosis", "vulvo_perineal_condylomatosis",
  "syphilis", "pelvic_inflammatory_disease", "genital_herpes", "molluscum_contagiosum", "aids", "hiv", "hepatitis_b", "hpv"];
const URGENCY = ["low", "moderate", "high"];
export const ADVICE = { low: "Routine 3-year recall", moderate: "Early 12-month recall", high: "Immediate colposcopy referral" };

/** Facts as the daily pipeline cleans them: no answer becomes the typical value, extreme values are held at the 99% limit. */
export function clean(model, facts) {
  return Object.fromEntries(Object.entries(model.typical).map(([name, typical]) => {
    const value = facts[name] ?? typical;
    return [name, name in model.caps ? Math.min(value, model.caps[name]) : value];
  }));
}

/** The 32 facts, plus the 5 that the pipeline builds from them. */
export function withBuiltFeatures(f) {
  return {
    ...f,
    stds_total: INFECTIONS.reduce((sum, name) => sum + f["stds_" + name], 0),
    is_smoker: f.smokes === 1 ? 1 : 0,
    age_group: f.age < 25 ? 0 : f.age < 40 ? 1 : 2,
    contraceptive_iud: f.hormonal_contraceptives * f.iud,
    high_risk_stds: f.stds_hiv + f.stds_hpv > 0 ? 1 : 0,
  };
}

/** Every leaf with the questions on the way to it. "share" is the part of the training patients that went that way. */
export function prepare(model) {
  const leaves = [];
  for (const t of model.trees) {
    const walk = (node, path) => {
      if (t.left[node] < 0) { leaves.push({ score: Math.fround(t.value[node]), path }); return; }
      for (const [next, below] of [[t.left[node], true], [t.right[node], false]])
        walk(next, [...path, { feature: t.feature[node], limit: Math.fround(t.value[node]), below, share: t.cover[next] / t.cover[node] }]);
    };
    walk(0, []);
  }
  return { ...model, leaves };
}

const WEIGHT = [[], [1], [1 / 2, 1 / 2], [1 / 3, 1 / 6, 1 / 3], [1 / 4, 1 / 12, 1 / 12, 1 / 4]]; // Shapley: by number of players, then of the others present

/** XGBoost score, and (if asked) the exact SHAP value of every feature. */
export function score(model, x, explain = true) {
  let total = Math.log(model.base / (1 - model.base));
  const reasons = new Array(x.length).fill(0);
  for (const { score: leaf, path } of model.leaves) {
    if (!explain) { if (path.every(q => (x[q.feature] < q.limit) === q.below)) total += leaf; continue; }
    const players = new Map();
    for (const q of path) {
      const p = players.get(q.feature) || { known: 1, unknown: 1 };
      if ((x[q.feature] < q.limit) !== q.below) p.known = 0;
      p.unknown *= q.share;
      players.set(q.feature, p);
    }
    const list = [...players];
    if (list.every(([, p]) => p.known)) total += leaf;
    list.forEach(([feature, me], i) => {
      const others = list.filter((_, j) => j !== i);
      let sum = 0;
      for (let set = 0; set < 1 << others.length; set++) {
        let part = 1, present = 0;
        others.forEach(([, p], j) => { if (set >> j & 1) { part *= p.known; present++; } else part *= p.unknown; });
        sum += WEIGHT[list.length][present] * part;
      }
      reasons[feature] += leaf * (me.known - me.unknown) * sum;
    });
  }
  return { probability: 1 / (1 + Math.exp(-total)), reasons };
}

/** The K-means group whose centre is nearest, and how far each centre is. */
export function group({ groups }, x) {
  const distances = groups.centres.map(c => Math.sqrt(c.reduce((s, v, i) => s + ((x[i] - groups.mean[i]) / groups.scale[i] - v) ** 2, 0)));
  return { name: groups.names[distances.indexOf(Math.min(...distances))], distances };
}

/** One patient: both models, then the more urgent of the two. */
export function recommend(model, facts, explain = true) {
  const all = withBuiltFeatures(facts);
  const x = model.features.map(name => all[name]);
  const { probability, reasons } = score(model, x.map(Math.fround), explain);
  const risk = probability >= 0.6 ? "high" : probability >= 0.3 ? "moderate" : "low";
  const near = group(model, x);
  const final = URGENCY.indexOf(risk) > URGENCY.indexOf(near.name) ? risk : near.name;
  return {
    probability, risk, group: near.name, distances: near.distances, final, advice: ADVICE[final],
    reasons: model.features.map((feature, i) => ({ feature, value: reasons[i] })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value)),
  };
}
