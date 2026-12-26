// Runs the model exported by `python -m ufcdata app`. Same maths as ufcdata/model.py.
const DAY = 86400000;
const toDay = s => Date.UTC(+s.slice(0, 4), +s.slice(5, 7) - 1, +s.slice(8, 10)) / DAY;

// Everything the model needs to know about one fighter on a given day.
function inputs(model, f, day) {
  const v = {};
  model.stats.forEach((k, i) => (v[k] = f.s[i]));
  const since = d => (d ? day - toDay(d) : null);
  v.age = f.dob ? (day - toDay(f.dob)) / 365.25 : null;
  v.over_33 = v.age === null ? null : Math.max(v.age - 33, 0);
  v.long_layoff = f.last && since(f.last) > 420 ? 1 : 0;
  v.recent_ko_loss = f.ko && since(f.ko) < 400 ? 1 : 0;
  v.reach_in = f.reach;
  v.height_in = f.height;
  v.ko_share = (v.ko_wins + 0.99) / (v.ufc_wins + 3);
  v.sub_share = (v.sub_wins + 0.54) / (v.ufc_wins + 3);
  v.ko_loss_share = (v.ko_losses + 0.99) / (v.ufc_losses + 3);
  return v;
}

// red: 1 if the first fighter has the red corner, -1 if the second does, 0 if unknown.
function predict(model, fa, fb, { dayA, dayB, limit, womens, rounds, red = 0, top = false }) {
  const a = inputs(model, fa, dayA), b = inputs(model, fb, dayB);
  const debut = a.ufc_wins + fa.rec[1] + fa.rec[2] === 0 || b.ufc_wins + fb.rec[1] + fb.rec[2] === 0;
  const corner = { red, red_debut: debut ? red : 0, red_main: top ? red : 0 };
  const part = {};
  model.features.forEach((k, i) => {
    part[k] = k in corner ? corner[k] * model.coef[i] : a[k] === null || b[k] === null ? 0 : (a[k] - b[k]) * model.coef[i];
  });
  const why = {};
  let z = 0;
  for (const [g, ks] of Object.entries(model.groups)) {
    why[g] = ks.reduce((t, k) => t + part[k], 0);
    z += why[g];
  }
  const p = 1 / (1 + Math.exp(-z));
  const how = (win, lose, prob) => {
    const x = model.method_features.map((k, i) => {
      const v = k === "limit" ? limit ?? 170 : k === "womens" ? +womens
        : k === "five_rounds" ? +(rounds === 5)
        : k.startsWith("win_") ? win[k.slice(4)] : lose[k.slice(5)];
      return (v - model.method_mean[i]) / model.method_sd[i];
    });
    const e = model.method_coef.map((c, m) =>
      Math.exp(c.reduce((t, w, i) => t + w * x[i], model.method_intercept[m])));
    const sum = e.reduce((s, v) => s + v, 0);
    return e.map(v => (prob * v) / sum);
  };
  return { p, why, how: [...how(a, b, p), ...how(b, a, 1 - p)], a, b };
}

if (typeof module !== "undefined") module.exports = { predict, toDay };
