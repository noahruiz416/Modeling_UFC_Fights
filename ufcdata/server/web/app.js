// The whole front end. Everything it shows comes from the /v1 API, so any other program can do the same.
const $ = id => document.getElementById(id), view = $('view');
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const pct = p => Math.round(p * 100) + '%';
const day = s => s ? new Date(s.length > 10 ? s : s + 'T12:00').toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }) : '–';
const american = d => d == null ? '–' : d >= 2 ? '+' + Math.round((d - 1) * 100) : '−' + Math.round(100 / (d - 1));
const CLASSES = ['Strawweight', 'Flyweight', 'Bantamweight', 'Featherweight', 'Lightweight', 'Welterweight', 'Middleweight', 'Light Heavyweight', 'Heavyweight'];
const HOW = { 'KO/TKO': 'Knockout', Submission: 'Submission', Decision: 'Decision' };
const store = { get: k => { try { return localStorage.getItem(k) } catch { return null } }, set: (k, v) => { try { localStorage.setItem(k, v) } catch { } } };

async function api(path, method = 'GET', body) {
  const headers = {}, key = store.get('key');
  if (key) headers['X-API-Key'] = key;
  if (body) headers['Content-Type'] = 'application/json';
  let r;
  try { r = await fetch('/v1' + path, { method, headers, body: body && JSON.stringify(body) }) }
  catch { throw new Error('The server is not answering. Check that it is still running.') }
  if (r.status === 401) { askKey(); throw Object.assign(new Error('This server needs an API key.'), { key: true }) }
  if (r.status === 204) return null;
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail?.message || (Array.isArray(d.detail) ? d.detail.map(x => `${x.loc.at(-1)}: ${x.msg}`).join('. ') : 'Something went wrong on the server.'));
  return d;
}
function askKey() {
  view.innerHTML = `<form class="card" id="keyform"><div class="all"><h2>API key</h2><p class="note">This server is locked. Enter the key it was started with. It stays in this browser.</p>${store.get('key') ? '<p role="alert">That key did not work.</p>' : ''}</div><div class="all"><label for="key">Key</label><input id="key" type="password" autocomplete="current-password" pattern="[ -~]+" title="Plain letters, numbers and symbols" required></div><div class="do all"><button class="solid">Continue</button></div></form>`;
  $('keyform').onsubmit = e => { e.preventDefault(); store.set('key', $('key').value.trim()); route() };
}
const fail = e => { if (!e.key) view.innerHTML = `<div class="bad"><p>${esc(e.message)}</p></div>` };

// Predict
let S = { a: null, b: null, red: null, rounds: 3, weight_class: null, cid: null }, asked = 0;
function searchBox(side, value) {
  return `<div class="box"><label for="q${side}">${side === 'a' ? 'First fighter' : 'Second fighter'}</label><input id="q${side}" role="combobox" aria-expanded="false" aria-controls="l${side}" aria-autocomplete="list" autocomplete="off" spellcheck="false" placeholder="Search fighters" value="${esc(value)}"><ul id="l${side}" role="listbox" aria-label="Fighters" hidden></ul></div>`;
}
function combo(side, onPick) {
  const q = $('q' + side), l = $('l' + side); let hits = [], at = 0, turn = 0, timer, old = false;
  const close = () => { l.hidden = true; q.setAttribute('aria-expanded', 'false'); q.removeAttribute('aria-activedescendant') };
  const draw = () => {
    l.innerHTML = hits.length ? hits.map((f, i) => `<li role="option" id="${side}${i}" aria-selected="${i === at}" data-i="${i}">${esc(f.name)}<small>${esc([f.womens ? "Women's " + (f.weight_class || '').toLowerCase() : f.weight_class, f.record, f.last_fight ? 'last fought ' + f.last_fight.slice(0, 4) : 'UFC debut'].filter(Boolean).join(', '))}</small></li>`).join('') : '<li aria-disabled="true">No fighter by that name</li>';
    l.hidden = false; q.setAttribute('aria-expanded', 'true');
    if (!hits.length) q.removeAttribute('aria-activedescendant');
    if (hits.length) { q.setAttribute('aria-activedescendant', side + at); l.children[at]?.scrollIntoView({ block: 'nearest' }) }
  };
  // Invalidate requests as soon as the text changes, before the debounce expires.
  function reset() {
    clearTimeout(timer);
    turn++;
    hits = [];
    old = false;
    close();
  }
  async function find(text) {
    const t = ++turn;
    try {
      const data = await api('/fighters?limit=12&q=' + encodeURIComponent(text));
      if (t !== turn || document.activeElement !== q) return false;
      hits = data;
      at = 0;
      old = false;
      draw();
      return true;
    } catch (e) {
      if (e.key || t !== turn || document.activeElement !== q) return false;
      hits = [];
      old = true;
      draw();
      l.innerHTML = '<li aria-disabled="true">Could not load fighters. Press Enter to retry.</li>';
      return false;
    }
  }
  function pick(i) {
    const fighter = hits[i];
    if (!fighter) return;
    reset();
    q.value = fighter.name;
    onPick(fighter);
  }
  q.onfocus = () => { q.select(); old = true; find('') };
  q.oninput = () => {
    reset();
    old = true;
    timer = setTimeout(() => find(q.value), 120);
  };
  q.onblur = () => { reset(); q.value = S[side]?.name || '' };
  q.onkeydown = e => {
    if (e.isComposing) return;
    if (e.key === 'Escape') {
      reset();
      q.value = S[side]?.name || '';
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (hits.length) {
        at = (at + (e.key === 'ArrowDown' ? 1 : hits.length - 1)) % hits.length;
        draw();
      } else if (l.hidden) {
        clearTimeout(timer);
        find(q.value);
      }
    } else if (e.key === 'Enter' && (old || !l.hidden)) {
      e.preventDefault();
      clearTimeout(timer);
      if (old) find(q.value).then(ok => ok && pick(0));
      else pick(at);
    }
  };
  l.onmousedown = e => { e.preventDefault(); const li = e.target.closest('[data-i]'); if (li) pick(+li.dataset.i) };
}
function drawPredict() {
  view.innerHTML = `<h1 class="unseen">Predict a fight</h1><div class="pick">${searchBox('a', S.a?.name)}<button id="swap" type="button">Swap</button>${searchBox('b', S.b?.name)}</div><div id="out"></div>`;
  const set = side => f => { S = { ...S, [side]: f, cid: null, red: null, weight_class: null, rounds: 3 }; ask() };
  combo('a', set('a')); combo('b', set('b'));
  $('swap').onclick = () => { S = { ...S, a: S.b, b: S.a, cid: null, red: { a: 'b', b: 'a' }[S.red] || null }; $('qa').value = S.a?.name || ''; $('qb').value = S.b?.name || ''; ask() };
  ask();
}
const request = () => S.cid ? { cid: S.cid, app: 'web' } : { a: S.a.id, b: S.b.id, red: S.red, rounds: S.rounds, weight_class: S.weight_class, app: 'web' };
async function ask() {
  const t = ++asked, out = $('out');
  if (!S.a || !S.b) { out.innerHTML = '<p>Pick two fighters to see the prediction and the reasons for it, or start from an <a href="#/cards">upcoming fight</a>.</p>'; return }
  try { const r = await api('/predictions', 'POST', { ...request(), save: false }); if (t === asked && $('out') === out) drawAnswer(r) }
  catch (e) { if (t === asked && $('out') === out && !e.key) out.innerHTML = `<div class="bad"><p>${esc(e.message)}</p></div>` }
}
const last = n => { const w = n.replace(/ (Jr\.?|Sr\.?|I{2,3})$/, '').split(' '); return w.at(-1) };
function sides(r) { const a = last(r.a.name), b = last(r.b.name); return a === b ? [r.a.name, r.b.name] : [a, b] }
function kind(f) {
  const k = f.archetype;
  if (!k) return `<div class="kind"><p><b>${esc(f.name)}</b></p><p class="note">At least five UFC fights are needed to assign a group.</p></div>`;
  return `<div class="kind"><p><b>${esc(f.name)}: ${esc(k.name)}</b></p>` + (k.more_than_most.length ? `<p>More than most: ${k.more_than_most.map(h => `${esc(h.habit)} (above ${h.above_percent}%)`).join(', ')}.</p>` : '') +
    `<p>Most similar: ${k.most_similar.map(esc).join(', ')}.</p><p class="note">${k.fit >= .8 ? 'Firm' : k.fit >= .5 ? 'Fair' : 'Loose'} fit${k.also ? `, with some ${esc(k.also.name.toLowerCase())}` : ''}.</p></div>`;
}
function drawAnswer(r) {
  const [sa, sb] = sides(r), top = Math.max(r.a_win, r.b_win), fav = r[r.favorite].name;
  const say = (top <= .525 ? 'Too close to call.' : top < .6 ? `${fav} by a slim margin.` : top < .7 ? `${fav} is the favorite.` : `${fav} is a strong favorite.`) + ' ' + r.notes.join(' ');
  const sub = f => esc(f.record === '0-0' ? 'No UFC fights yet' : f.record + ' in the UFC') + (f.archetype ? ' · ' + esc(f.archetype.name) : '');
  const heads = `<div class="fly heads"><span>${esc(sa)}</span><b></b><span>${esc(sb)}</span></div>`;
  const row = (l, x, y, tx, ty, mx) => `<div class="fly"><div class="half">${x ? `<i style="width:${x / mx * 66}%"></i>` : ''}${tx}</div><b>${esc(l)}</b><div class="half">${y ? `<i style="width:${y / mx * 66}%"></i>` : ''}${ty}</div></div>`;
  const how = Object.keys(HOW), mh = Math.max(...how.flatMap(m => [r.how.a[m], r.how.b[m]])), mw = Math.max(8, ...r.reasons.map(x => x.points));
  const name = f => `<div class="name"><a href="#/fighter/${esc(f.id)}">${esc(f.name)}</a></div><p>${sub(f)}</p>`;
  const opt = (v, t, on) => `<option value="${esc(v)}"${on ? ' selected' : ''}>${esc(t)}</option>`;
  // Changing an option redraws the page, so keep what was typed and where the focus was
  const who = JSON.stringify([r.a.id, r.b.id]), same = $('save')?.dataset.who === who, focus = document.activeElement.id;
  const typed = same ? ['side', 'mine', 'stake', 'odds', 'memo'].map(i => [i, $(i).value]) : [];
  $('out').innerHTML = `<div class="stage" style="--p:${r.a_win * 100}"><div class="field"></div><div class="in"><div>${name(r.a)}</div><div class="r">${name(r.b)}</div><div class="big">${pct(r.a_win)}</div><div class="big r">${100 - Math.round(r.a_win * 100)}%</div><p class="say" aria-live="polite">${esc(say)}</p></div></div>
  <div class="opts">${S.cid ? `<p class="note">${esc(r.event)}, ${day(r.date)}. ${esc(r.weight_class || '')}, ${esc(r.rounds)} rounds.${r.odds ? ` ${esc(r.odds.book)}: ${american(r.odds.a)} / ${american(r.odds.b)}.` : ''}</p>` :
    `<div><label for="cls">Weight class</label><select id="cls">${r.weight_class ? '' : opt('', 'Not set', true)}${CLASSES.map(c => opt(c, c, c === r.weight_class)).join('')}</select></div><div><label for="rds">Rounds</label><select id="rds">${opt(3, '3 rounds', r.rounds === 3)}${opt(5, '5 rounds', r.rounds === 5)}</select></div><div><label for="cor">Red corner</label><select id="cor">${opt('', 'Not set', !r.red)}${opt('a', sa, r.red === 'a')}${opt('b', sb, r.red === 'b')}</select></div>`}</div>
  <form class="card" id="save" data-who="${esc(who)}"><div class="all"><h2>Save it</h2><p class="note">The prediction will be saved and graded after the fight. Adding your own pick is optional.</p></div>
   <div><label for="side">Your pick</label><select id="side">${opt('', 'No pick', true)}${opt('a', sa)}${opt('b', sb)}</select></div><div><label for="mine">Your chance, %</label><input id="mine" inputmode="decimal" placeholder="60"></div><div><label for="stake">Paper bet, $</label><input id="stake" inputmode="decimal" placeholder="50"></div><div><label for="odds">Odds</label><input id="odds" placeholder="+150 or 2.5"></div>
   <div class="all"><label for="memo">Note</label><input id="memo" maxlength="500"></div><div class="do all"><button class="solid">Save prediction</button><span id="said" aria-live="polite"></span></div></form>
  <div class="cols"><div><h2>How it could end</h2><p class="note">Chance of a decision: ${pct(r.goes_to_decision)}. Rounding can put the total above or below 100%.</p>${heads}${how.map(m => row(HOW[m], r.how.a[m], r.how.b[m], pct(r.how.a[m]), pct(r.how.b[m]), mh)).join('')}</div>
   <div><h2>Why the model leans that way</h2><p class="note">Roughly how many points each area moves the win chance.</p>${heads}${r.reasons.map(x => { const a = x.toward === 'a', v = '+' + (x.points < 1 ? x.points.toFixed(1) : Math.round(x.points)); return row(x.area, a ? x.points : 0, a ? 0 : x.points, a ? v : '', a ? '' : v, mw) }).join('')}</div>
   <div><h2>What kind of fighters</h2><p class="note">Fighters are sorted into six groups with similar career stats. The groups do not change the prediction.</p>${kind(r.a)}${kind(r.b)}</div></div>`;
  if (!S.cid) {
    $('cls').onchange = e => { S.weight_class = e.target.value; ask() };
    $('rds').onchange = e => { S.rounds = +e.target.value; ask() };
    $('cor').onchange = e => { S.red = e.target.value || null; ask() };
  }
  for (const [i, v] of typed) $(i).value = v;
  if (document.activeElement === document.body) $(focus)?.focus();
  const shown = request();  // the fighters can change again before this is submitted
  $('save').onsubmit = e => save(e, shown);
}
function number(id, what) { const t = $(id).value.trim().replace(/,(\d{1,2})$/, '.$1').replace(/[$%,]/g, ''); if (!t) return null; const v = +t; if (!Number.isFinite(v) || v <= 0) throw new Error(`${what} should be a number above zero.`); return v }
function decimalOdds() {
  const t = $('odds').value.trim().replace('−', '-').replace(',', '.'); if (!t) return null; const v = +t;
  if (Number.isFinite(v)) { if (v >= 100) return 1 + v / 100; if (v <= -100) return 1 - 100 / v; if (v > 1 && !t.startsWith('+')) return v }
  throw new Error('Write the odds like +150, -120 or 2.5.');
}
async function save(e, shown) {
  e.preventDefault(); const said = $('said'), btn = e.submitter || e.target.querySelector('button');
  try {
    const side = $('side').value, chance = number('mine', 'Your chance'), stake = number('stake', 'The bet'), odds = decimalOdds(), note = $('memo').value.trim() || null;
    if (!side && (chance || stake || odds || note)) throw new Error('Choose who you are picking first.');
    if (chance >= 100) throw new Error('Your chance should be below 100.');
    if (stake && !odds) throw new Error('A bet needs odds.');
    btn.disabled = true; said.textContent = 'Saving';
    const p = await api('/predictions', 'POST', shown);
    if (side) await api('/picks', 'POST', { prediction_id: p.id, side, chance: chance && chance / 100, stake, odds, note });
    said.innerHTML = `${p.new || side ? 'Saved.' : 'Already saved.'} See it under <a href="#/saved">Saved</a>.`;
  } catch (x) { said.textContent = x.message }
  btn.disabled = false;
}

// Upcoming
async function drawCards() {
  const cards = await api('/cards');
  return () => {
    view.innerHTML = `<h1>Upcoming</h1>` + (cards.length ? cards.map(c => `<section><h2>${esc(c.event)}</h2><p class="note">${day(c.date)}</p><div class="bouts">${c.fights.map(f => {
      const a = Math.round(f.p * 100), n = (s, on) => on ? `<b>${esc(s)}</b>` : esc(s);
      return `<a class="bout" href="#/fight/${esc(f.cid)}"><span>${n(f.a, a > 50)}</span><span class="r">${n(f.b, a < 50)}</span><span class="bar"><i style="width:${f.p * 100}%"></i><i></i></span><span>${a}%</span><span class="r">${100 - a}%</span><small>${esc([(f.womens ? "Women's " : '') + f.weight_class, f.rounds + ' rounds', f.odds && `${f.odds.book} ${american(f.odds.a)} / ${american(f.odds.b)}`].filter(Boolean).join(', '))}</small></a>`;
    }).join('')}</div></section>`).join('') : '<p>No cards saved yet. Use “Get new results” at the bottom of the page.</p>');
  };
}

// Saved
let F = { q: '', status: '', source: '', picks: false }, page = 0;
const ROWS = 50;
async function drawSaved() {
  view.innerHTML = `<h1>Saved predictions</h1><div class="opts"><div><label for="fq">Search</label><input id="fq" value="${esc(F.q)}" placeholder="Fighter, event or app"></div><div><label for="fs">Result</label><select id="fs"><option value="">Any</option><option value="waiting">Waiting</option><option value="graded">Graded</option></select></div><div><label for="fo">Made by</label><select id="fo"><option value="">Everything</option><option value="asked">Asked for</option><option value="card">Upcoming cards</option><option value="picks">With my pick</option></select></div></div><div id="rows"></div>`;
  $('fs').value = F.status; $('fo').value = F.picks ? 'picks' : F.source;
  let t; const again = () => { page = 0; show() };
  $('fq').oninput = e => { F.q = e.target.value; clearTimeout(t); t = setTimeout(again, 200) };
  $('fs').onchange = e => { F.status = e.target.value; again() };
  $('fo').onchange = e => { F.picks = e.target.value === 'picks'; F.source = F.picks ? '' : e.target.value; again() };
  await rows();
}
let turn = 0;
const show = () => rows().catch(e => { if ($('rows')) fail(e) });
async function rows() {
  const t = ++turn, q = new URLSearchParams({ limit: ROWS, offset: page * ROWS });
  for (const k of ['q', 'status', 'source']) if (F[k]) q.set(k, F[k]);
  if (F.picks) q.set('picks', 'true');
  const d = await api('/predictions?' + q), box = $('rows'); if (t !== turn || !box) return;
  if (page && d.total <= page * ROWS) { page = Math.max(0, Math.ceil(d.total / ROWS) - 1); return rows() }  // the last row of the last page was deleted
  if (!d.total) { box.innerHTML = `<p>${F.q || F.status || F.source || F.picks ? 'Nothing matches that.' : 'Nothing saved yet. <a href="#/">Predict a fight</a> to start.'}</p>`; return }
  box.innerHTML = `<div class="scroll"><table><thead><tr><th>Fight</th><th>Model</th><th>Result</th><th>My pick</th><th class="opt">Made</th><td></td></tr></thead><tbody>${d.results.map(savedRow).join('')}</tbody></table></div><div class="do" style="margin-top:16px"><button id="prev" ${page ? '' : 'disabled'}>Newer</button><button id="next" ${(page + 1) * ROWS < d.total ? '' : 'disabled'}>Older</button><span class="note">${page * ROWS + 1} to ${Math.min(d.total, (page + 1) * ROWS)} of ${d.total}</span></div>`;
  const turnTo = by => () => { $('prev').disabled = $('next').disabled = true; page += by; show() };
  $('prev').onclick = turnTo(-1); $('next').onclick = turnTo(1);
  for (const b of box.querySelectorAll('[data-del]')) b.onclick = async () => { b.disabled = true; try { await api('/predictions/' + b.dataset.del, 'DELETE'); await rows() } catch (e) { b.disabled = false; b.textContent = e.message } };
}
function savedRow(p) {
  const fav = p.a_win >= .5, who = s => s === 'a' ? p.a : p.b, k = p.pick;
  const result = p.status === 'graded' ? `${esc(who(p.outcome))} won<small>${esc(HOW[p.method] || p.method || '')}. Model was ${p.correct ? 'right' : 'wrong'}</small>` : p.status === 'no winner' ? 'No winner' : p.status === 'not counted' ? 'Not counted<small>May have been made after the fight</small>' : p.status === 'no result' ? 'No result<small>Probably called off</small>' : 'Waiting';
  const mine = !k ? '–' : `${esc(who(k.side))}${k.chance ? ' ' + pct(k.chance) : ''}<small>${[k.stake && `$${k.stake} at ${american(k.odds)}`, k.profit != null && (k.profit < 0 ? '−$' : '+$') + Math.abs(k.profit).toFixed(2), k.correct == null ? (p.status === 'graded' ? 'not counted, made after the fight' : '') : k.correct ? 'right' : 'wrong', k.note && esc(k.note)].filter(Boolean).join('. ')}</small>`;
  return `<tr class="saved"><td>${esc(p.a)} vs. ${esc(p.b)}<small>${p.event ? esc(p.event) + ', ' : ''}${p.fight_date ? day(p.fight_date) : 'No date set'}</small></td><td data-l="Model">${esc(who(fav ? 'a' : 'b'))} ${pct(Math.max(p.a_win, p.b_win))}</td><td data-l="Result">${result}</td><td data-l="My pick">${mine}</td><td class="opt">${day(p.made_at)}<small>${esc(p.source === 'card' ? 'automatic' : p.app || 'API')}</small></td><td>${p.source === 'asked' && !p.outcome ? `<button data-del="${esc(p.id)}" aria-label="Delete ${esc(p.a)} vs. ${esc(p.b)}">Delete</button>` : ''}</td></tr>`;
}

// Record
async function drawRecord() {
  const r = await api('/record'), b = r.backtest, k = r.picks;
  const row = (n, s) => `<tr><td>${n}</td><td class="num">${s.fights}</td><td class="num">${s.accuracy == null ? '–' : (s.accuracy * 100).toFixed(1) + '%'}</td><td class="num">${s.log_loss == null ? '–' : s.log_loss.toFixed(3)}</td></tr>`;
  const head = '<thead><tr><td></td><th class="num">Fights</th><th class="num">Accuracy</th><th class="num">Log loss</th></tr></thead>';
  return () => {
    view.innerHTML = `<h1>Record</h1><div class="figs"><div><span class="big">${r.all.accuracy == null ? '–' : pct(r.all.accuracy)}</span>${r.all.fights ? `${r.all.right} of ${r.all.fights} saved predictions right` : 'No saved prediction has a result yet'}</div><div><span class="big">${r.waiting}</span>waiting for a result</div><div><span class="big">${k.graded ? `${k.right}-${k.graded - k.right}` : k.made}</span>${k.graded ? `your picks. The model went ${k.model_right}-${k.graded - k.model_right} on the same fights` : 'picks of yours'}</div>${k.bets ? `<div><span class="big">${k.profit < 0 ? '−' : '+'}$${Math.abs(k.profit).toFixed(0)}</span>on $${k.staked.toFixed(0)} of paper bets</div>` : ''}</div>
    <section><h2>Predictions saved before the fight</h2><p class="note">Each fight counts once, using the last prediction made before it. Log loss scores the percentages. Lower is better, and a coin flip scores 0.693.</p><div class="scroll"><table>${head}<tbody>${row('All', r.all)}${row('Upcoming cards', r.card)}${row('Asked for', r.asked)}${row('Model, where odds exist', r.against_odds.model)}${row('Betting odds, same fights', r.against_odds.odds)}</tbody></table></div></section>` +
      (b ? `<section><h2>Tested on past fights</h2><p class="note">Every fight since ${b.from}, predicted by a model that had only seen earlier years.</p><div class="scroll"><table>${head}<tbody>${row('Model', { fights: b.fights, accuracy: b.accuracy, log_loss: b.log_loss })}${row('Model, where odds exist', { fights: b.with_odds.n, accuracy: b.with_odds.v3.acc, log_loss: b.with_odds.v3.loss })}${row('Betting odds, same fights', { fights: b.with_odds.n, accuracy: b.with_odds.odds.acc, log_loss: b.with_odds.odds.loss })}</tbody></table></div></section>` : '') +
      `<section><h2>Models</h2><p class="note">A new one is saved every time it retrains.</p><div class="scroll"><table><thead><tr><th>Model</th><th>First used</th><th>Results through</th><th class="num">Fights learned from</th><th class="num">Predictions</th></tr></thead><tbody>${r.models.map(m => `<tr><td>${esc(m.id)}</td><td>${day(m.first_used)}</td><td>${day(m.trained_through)}</td><td class="num">${m.trained_on.toLocaleString()}</td><td class="num">${m.predictions}</td></tr>`).join('')}</tbody></table></div></section>`;
  };
}

// Fighter
async function drawFighter(id) {
  const f = await api('/fighters/' + encodeURIComponent(id));
  return () => {
    const feet = h => h ? `${Math.floor(h / 12)}'${Math.round(h % 12)}"` : null, age = f.born && Math.floor((Date.now() - new Date(f.born)) / 31557600000);
    const facts = [f.record === '0-0' ? 'No UFC fights yet' : f.record + ' in the UFC', f.weight_class && (f.womens ? "Women's " + f.weight_class.toLowerCase() : f.weight_class), age && `age ${age}`, feet(f.height_in), f.reach_in && `${f.reach_in}" reach`, f.stance?.toLowerCase()].filter(Boolean);
    const pts = f.fights.filter(x => x.rating_after != null).reverse();
    view.innerHTML = `<div><h1>${esc(f.name)}</h1><p>${f.nickname ? `“${esc(f.nickname)}” · ` : ''}${esc(facts.join(' · '))}</p></div><div class="do"><button class="solid" id="use">Predict a fight</button></div>
    ${pts.length > 1 ? `<section><h2>Rating after each fight</h2><p class="note">Everyone starts at 1500. Beating better opponents moves it up more.</p><div class="plot" id="plot"></div></section>` : ''}
    <section><h2>What kind of fighter</h2>${kind(f)}</section>
    ${f.fights.length ? `<section><h2>UFC fights</h2><div class="scroll"><table><thead><tr><th>Date</th><th>Opponent</th><th>Result</th><th class="num">Rating after</th></tr></thead><tbody>${f.fights.map(x => `<tr><td>${day(x.date)}</td><td><a href="#/fighter/${esc(x.opponent_id)}">${esc(x.opponent)}</a><small>${esc(x.event)}</small></td><td>${esc({ win: 'Won', loss: 'Lost', draw: 'Draw', no_contest: 'No contest' }[x.result] || x.result)}<small>${esc(HOW[x.method] || x.method)}${x.round && x.method !== 'Decision' ? ', round ' + x.round : ''}</small></td><td class="num">${x.rating_after == null ? '–' : Math.round(x.rating_after)}</td></tr>`).join('')}</tbody></table></div></section>` : ''}
    ${f.predictions.length ? `<section><h2>Saved predictions</h2><div class="scroll"><table><tbody>${f.predictions.map(p => `<tr><td>${esc(p.a)} vs. ${esc(p.b)}<small>${esc(p.event || 'Asked for')}</small></td><td>${esc(p.a_win >= .5 ? p.a : p.b)} ${pct(Math.max(p.a_win, p.b_win))}</td><td>${day(p.made_at)}</td></tr>`).join('')}</tbody></table></div></section>` : ''}`;
    $('use').onclick = () => { S = { a: { id: f.id, name: f.name }, b: null, red: null, rounds: 3, weight_class: null, cid: null }; location.hash = '#/' };
    if (pts.length > 1) line($('plot'), pts);
  };
}
function line(box, pts) {
  const W = Math.max(300, box.clientWidth), H = 280, L = 44, R = 46, T = 14, B = 30, t = pts.map(p => +new Date(p.date)), v = pts.map(p => p.rating_after);
  let lo = Math.floor(Math.min(1500, ...v) / 100) * 100, hi = Math.ceil(Math.max(1500, ...v) / 100) * 100; if (lo === hi) hi += 100;
  const x = d => L + (d - t[0]) / (t.at(-1) - t[0] || 1) * (W - L - R), y = r => T + (hi - r) / (hi - lo) * (H - T - B), step = hi - lo > 500 ? 200 : 100, grid = [], years = [];
  for (let r = lo; r <= hi; r += step) grid.push(r);
  const y0 = new Date(t[0]).getFullYear() + 1, y1 = new Date(t.at(-1)).getFullYear(), each = Math.max(1, Math.ceil((y1 - y0 + 1) / Math.max(2, Math.floor((W - L - R) / 80))));
  for (let q = y0; q <= y1; q += each) years.push(q);
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Rating after each fight. The table of fights below has the numbers.">${grid.map(r => `<line x1="${L}" x2="${W - R}" y1="${y(r)}" y2="${y(r)}" stroke="var(--line)"/><text x="${L - 8}" y="${y(r) + 4}" text-anchor="end">${r}</text>`).join('')}${years.map(q => `<text x="${x(+new Date(q + '-01-01'))}" y="${H - 6}" text-anchor="middle">${q}</text>`).join('')}<path d="M${pts.map((p, i) => `${x(t[i]).toFixed(1)} ${y(v[i]).toFixed(1)}`).join('L')}" fill="none" stroke="var(--blue)" stroke-width="2" stroke-linejoin="round"/>${pts.map((p, i) => `<circle cx="${x(t[i])}" cy="${y(v[i])}" r="4.5" fill="var(--blue)" stroke="var(--bg)" stroke-width="2"/>`).join('')}<text x="${x(t.at(-1)) + 9}" y="${y(v.at(-1)) + 4}" style="fill:var(--ink);font-weight:600">${Math.round(v.at(-1))}</text><line id="hair" y1="${T}" y2="${H - B}" stroke="var(--soft)" visibility="hidden"/></svg>`;
  const svg = box.firstChild, tip = $('tip'), hair = svg.querySelector('#hair');
  svg.onpointermove = e => {
    const b = svg.getBoundingClientRect(), at = (e.clientX - b.left) / b.width * W, i = t.reduce((m, d, j) => Math.abs(x(d) - at) < Math.abs(x(t[m]) - at) ? j : m, 0), p = pts[i];
    hair.setAttribute('x1', x(t[i])); hair.setAttribute('x2', x(t[i])); hair.setAttribute('visibility', 'visible');
    tip.textContent = `${Math.round(v[i])} after ${{ win: 'beating', loss: 'losing to', draw: 'a draw with' }[p.result] || 'fighting'} ${p.opponent}, ${day(p.date)}`; tip.hidden = false;
    tip.style.top = b.top + 8 + 'px'; tip.style.left = Math.max(8, Math.min(b.left + x(t[i]) / W * b.width + 12, innerWidth - tip.offsetWidth - 8)) + 'px';
  };
  svg.onpointerleave = () => { tip.hidden = true; hair.setAttribute('visibility', 'hidden') };
}

// Pages
let going = 0;
async function route() {
  const g = ++going, [, name = '', id] = location.hash.split('/'); $('tip').hidden = true;
  const here = { fight: '', fighter: null }[name] === undefined ? name : { fight: '', fighter: null }[name];
  for (const a of document.querySelectorAll('nav a')) a.getAttribute('href') === '#/' + here ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current');
  try {
    if (name === 'cards' || name === 'record' || name === 'fighter' && id) { const show = await { cards: drawCards, record: drawRecord, fighter: () => drawFighter(decodeURIComponent(id || '')) }[name](); if (g === going) show() }
    else if (name === 'saved') await drawSaved();
    else {
      if (name === 'fight') {
        const f = (await api('/cards')).flatMap(c => c.fights).find(f => f.cid === id); if (g !== going) return;
        if (!f) throw new Error('That fight is no longer on an upcoming card.');
        S = { a: { id: f.a_id, name: f.a }, b: { id: f.b_id, name: f.b }, red: 'a', rounds: f.rounds, weight_class: null, cid: f.cid };
      } else if (S.cid) S = { a: null, b: null, red: null, rounds: 3, weight_class: null, cid: null };
      drawPredict();
    }
    if (g === going) { document.title = [view.querySelector('h1')?.textContent, 'UFC fight predictor'].filter(Boolean).join(' | '); scrollTo(0, 0) }
  } catch (e) { if (g === going) fail(e) }
  health();
}
let poll, wasRunning = false;
async function health() {
  clearTimeout(poll);
  try {
    const h = await api('/health'), u = h.update, run = u.state === 'running'; $('update').disabled = run;
    $('fresh').textContent = `Results through ${day(h.results_through)}. ` + (run ? 'Getting new results. This takes a few minutes.' : u.state === 'failed' ? 'The last update failed: ' + u.why : u.state === 'done' ? `Updated. ${u.new_results} new results, ${u.new_predictions} new predictions.` : 'Not affiliated with the UFC.');
    if (run) poll = setTimeout(health, 5000); else if (wasRunning) { wasRunning = false; if (u.state === 'done') route() }
    wasRunning = run;
  } catch (e) { $('fresh').textContent = e.message }
}
$('update').onclick = async () => { try { await api('/update', 'POST'); health() } catch (e) { $('fresh').textContent = e.message } };
addEventListener('hashchange', route); route();
