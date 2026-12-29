"""Exercise the API client's combobox with controlled response order."""
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_search_ignores_superseded_and_dismissed_requests():
    script = Path(__file__).parents[1] / "ufcdata/server/web/app.js"
    subprocess.run(["node", "-e", r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const field = { value: '', select() {}, setAttribute() {}, removeAttribute() {} };
const list = { hidden: true, children: [] };
const doc = { activeElement: field, getElementById: id => ({ qa: field, la: list })[id] || {} };
const pending = [];
const context = { document: doc, setTimeout, clearTimeout, fetch: () => new Promise(resolve => pending.push(resolve)) };
const source = fs.readFileSync(process.argv[1], 'utf8');
vm.runInNewContext(source.slice(0, source.indexOf('function drawPredict')), context);
const selected = [];
context.combo('a', f => selected.push(f.name));
const resolveNext = async name => {
  pending.shift()({ok: true, json: async () => [{name}]});
  await new Promise(resolve => setImmediate(resolve));
};
const press = key => field.onkeydown({key, preventDefault() {}});
(async () => {
  field.onfocus();
  field.value = 'Bo';
  field.oninput();
  await resolveNext('Stale');
  assert.equal(list.hidden, true);
  press('Enter');
  press('Escape');
  await resolveNext('Bo');
  assert.deepEqual(selected, []);
  assert.equal(list.hidden, true);
  field.value = 'Al';
  field.oninput();
  press('Enter');
  await resolveNext('Al');
  assert.deepEqual(selected, ['Al']);
  vm.runInNewContext("S.a = { name: 'Bo' }", context);
  field.onblur();
  assert.equal(field.value, 'Bo');
})().catch(e => { console.error(e); process.exitCode = 1 });
""", str(script)], check=True)
