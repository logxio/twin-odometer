// SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Dual-implementation parity: the exact <script id="twin-odometer-verifier">
// shipped in docs/index.html against src/twin_odometer/receipt.py.
// Both sides read the same bytes from the same files.
// Run: node --test tests/test_js_verifier.mjs
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const RECEIPTS = path.join(ROOT, 'results', 'cpu', 'sample_receipts');
const HTML = readFileSync(path.join(ROOT, 'docs', 'index.html'), 'utf8');
const COMMITTED = JSON.parse(readFileSync(path.join(ROOT, 'results', 'cpu', 'receipt_verification.json'), 'utf8'));
const ATTACKS = ['one_byte_text_edit', 'rewrite_level_flip', 'middle_row_deletion',
  'anchor_mismatch', 'forged_payload', 'rehashed_action_flip'];

const block = HTML.match(/<script id="twin-odometer-verifier">([\s\S]*?)<\/script>/);
assert.ok(block, 'verifier script block missing from docs/index.html');
const context = vm.createContext({});
vm.runInContext(block[1], context, { filename: 'docs/index.html#twin-odometer-verifier' });
const V = context.TwinOdometerVerifier;

const PY_ORACLE = String.raw`
import json, sys
from twin_odometer.receipt import VerificationError, verify_receipt_bundle
request = json.load(sys.stdin)
out = {"verify": [], "attacks": {}}
for path, anchor in request.get("verify", []):
    try:
        out["verify"].append({"ok": True, "result": verify_receipt_bundle(path, anchor)})
    except VerificationError as exc:
        out["verify"].append({"ok": False, "code": exc.code})
if request.get("attack_files"):
    from twin_odometer.experiments import coherent_chain_replacement_probe, receipt_tamper_probes
    for path in request["attack_files"]:
        with open(path, encoding="utf-8") as handle:
            bundle = json.load(handle)
        probes = receipt_tamper_probes(bundle)
        out["attacks"][path] = {"codes": {k: v["code"] for k, v in probes["attacks"].items()},
                                "replacement": coherent_chain_replacement_probe(bundle)}
json.dump(out, sys.stdout)
`;

function python(request) {
  const run = spawnSync(process.env.PYTHON || 'python3', ['-S', '-c', PY_ORACLE], {
    cwd: ROOT, input: JSON.stringify(request), encoding: 'utf8', maxBuffer: 256 * 1024 * 1024,
    env: { ...process.env, PYTHONPATH: path.join(ROOT, 'src'), PYTHONDONTWRITEBYTECODE: '1' },
  });
  assert.equal(run.status, 0, run.stderr);
  return JSON.parse(run.stdout);
}

// Results built inside the vm realm: normalize to this realm before deep comparison.
const plain = (value) => JSON.parse(JSON.stringify(value));
const jsCheck = (source, anchor) => plain(V.check(source, anchor));

function assertSameVerdict(js, py, label) {
  assert.equal(js.ok, py.ok, `${label}: verdict ${js.code} vs ${py.code}`);
  if (!py.ok) {
    assert.equal(js.code, py.code, `${label}: error code`);
    return;
  }
  const a = js.result, b = py.result;
  for (const key of ['verified', 'anchor', 'rows', 'posterior_exact', 'joint_likelihoods_exact', 'pml_ratio_exact', 'budget_bits', 'channel_scope']) {
    assert.deepEqual(a[key], b[key], `${label}: ${key}`);
  }
  assert.ok(Math.abs(a.cumulative_exact_pml_bits - b.cumulative_exact_pml_bits) <= 1e-12, `${label}: cumulative bits`);
  assert.ok(Math.abs(a.max_cumulative_exact_pml_bits - b.max_cumulative_exact_pml_bits) <= 1e-12, `${label}: max bits`);
}

const bundleFiles = readdirSync(RECEIPTS).filter((f) => /^p\d{3}\.json$/.test(f)).sort();
const committedAnchor = Object.fromEntries(COMMITTED.rows.map((r) => [path.basename(r.file), r.anchor]));
let scratch;
before(() => { scratch = mkdtempSync(path.join(os.tmpdir(), 'twin-js-verifier-')); });
after(() => { if (scratch) rmSync(scratch, { recursive: true, force: true }); });

function writeCase(name, text) {
  const file = path.join(scratch, name);
  writeFileSync(file, text, 'utf8');
  return file;
}

test('pure-JS SHA-256 matches FIPS 180-4 vectors, including multi-block and UTF-8 input', () => {
  assert.equal(V.sha256(''), 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
  assert.equal(V.sha256('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  assert.equal(V.sha256('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'),
    '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1');
  assert.equal(V.sha256('a'.repeat(1000)), '41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3');
  for (const text of ['h\u00e9\u4e2d\u{1F600}', 'x'.repeat(55), 'x'.repeat(56), 'x'.repeat(64), '\u2028\u00ff'.repeat(40)]) {
    assert.equal(V.sha256(text), createHash('sha256').update(text, 'utf8').digest('hex'));
  }
});

test('Python float repr and canonical JSON are reproduced byte for byte', () => {
  const cases = [[0, '0.0'], [1.25, '1.25'], [1e16, '1e+16'], [1e15, '1000000000000000.0'], [1e-5, '1e-05'],
    [0.0001, '0.0001'], [0.19217429599555025, '0.19217429599555025'], [-0, '-0.0'], [123.0, '123.0'], [2.5e-300, '2.5e-300']];
  for (const [value, expected] of cases) assert.equal(V.pyFloatRepr(value), expected);
  const text = readFileSync(path.join(RECEIPTS, 'p066.json'), 'utf8');
  const row = V.parseJson(text).rows[0];
  assert.equal(V.hashRow(row), row.hash);
});

test(`exact parity with Python across all ${bundleFiles.length} held-out receipts`, () => {
  assert.equal(bundleFiles.length, 60);
  const files = bundleFiles.map((f) => path.join(RECEIPTS, f));
  const py = python({ verify: files.flatMap((f) => [[f, null], [f, committedAnchor[path.basename(f)]]]) }).verify;
  let verified = 0;
  files.forEach((file, i) => {
    const text = readFileSync(file, 'utf8');
    const name = path.basename(file);
    assertSameVerdict(jsCheck(text), py[2 * i], name);
    const pinned = jsCheck(text, committedAnchor[name]);
    assertSameVerdict(pinned, py[2 * i + 1], name + ' pinned');
    assert.equal(pinned.ok, true, name);
    verified += pinned.ok;
  });
  assert.equal(verified, 60);
  assert.equal(COMMITTED.verified_bundles, 60);
});

test('JSONL p066 receipt replays identically to its JSON twin', () => {
  const jsonl = path.join(RECEIPTS, 'p066.jsonl');
  const [py] = python({ verify: [[jsonl, committedAnchor['p066.json']]] }).verify;
  const js = jsCheck(readFileSync(jsonl, 'utf8'), committedAnchor['p066.json']);
  assertSameVerdict(js, py, 'p066.jsonl');
  assert.deepEqual(js.result.posterior_exact, { 0: '735/787', 1: '52/787' });
});

test('six tamper attacks and coherent chain replacement agree on all 60 receipts', () => {
  const originals = bundleFiles.map((f) => path.join(RECEIPTS, f));
  const cases = [];
  for (const file of originals) {
    const bundle = V.parseJson(readFileSync(file, 'utf8'));
    for (const name of [...ATTACKS, 'coherent_chain_replacement']) {
      const text = V.canonicalJson(V.attack(name, bundle));
      cases.push({ file, name, text, path: writeCase(`${path.basename(file, '.json')}-${name}.json`, text), anchor: bundle.anchor });
    }
  }
  const py = python({
    verify: cases.flatMap((c) => [[c.path, null], [c.path, c.anchor]]),
    attack_files: originals,
  });
  let rejected = 0;
  cases.forEach((c, i) => {
    const label = `${path.basename(c.file)} ${c.name}`;
    const js = jsCheck(c.text), jsPinned = jsCheck(c.text, c.anchor);
    assertSameVerdict(js, py.verify[2 * i], label);
    assertSameVerdict(jsPinned, py.verify[2 * i + 1], label + ' pinned');
    const reference = py.attacks[c.file];
    if (c.name === 'coherent_chain_replacement') {
      assert.equal(js.ok, true, `${label}: internally valid without anchor`);
      assert.equal(reference.replacement.internally_valid_without_anchor, true);
      assert.equal(js.result.anchor, reference.replacement.replacement_anchor, `${label}: replacement anchor`);
      assert.equal(jsPinned.code, 'EXTERNAL_ANCHOR_MISMATCH');
      assert.equal(reference.replacement.code, 'EXTERNAL_ANCHOR_MISMATCH');
    } else {
      assert.equal(js.ok, false, `${label}: must be rejected`);
      assert.equal(js.code, reference.codes[c.name], `${label}: code vs experiments.receipt_tamper_probes`);
    }
    rejected += !jsPinned.ok;
  });
  assert.equal(rejected, cases.length);
  const p066 = cases.filter((c) => c.file.endsWith('p066.json'));
  for (const c of p066) {
    const js = jsCheck(c.text);
    if (c.name === 'coherent_chain_replacement') {
      assert.equal(js.result.anchor, COMMITTED.coherent_chain_replacement_probe.replacement_anchor);
    } else {
      assert.equal(js.code, COMMITTED.tamper_probes.attacks[c.name].code, `p066 ${c.name} vs committed`);
    }
  }
});

test('mutation fuzz: every field-level corruption yields the same verdict and code', () => {
  const values = [undefined, null, true, false, 0n, 1n, -1n, 0.0, 1.5, 2.0, '', 'x', '1/2', '0', '1',
    '0'.repeat(64), [], {}];
  const cases = [];
  const add = (label, text) => cases.push({ label, text, path: writeCase(`fuzz-${cases.length}.json`, text) });
  for (const name of ['p066.json', 'p062.json']) {
    const base = V.parseJson(readFileSync(path.join(RECEIPTS, name), 'utf8'));
    // Each corruption is checked twice: as is, and with the whole chain rehashed
    // so the hash layer passes and the exact semantic replay has to catch it.
    const rehash = (bundle) => {
      let previous = '0'.repeat(64);
      for (const row of bundle.rows) {
        if (row === null || typeof row !== 'object' || Array.isArray(row)) return bundle;
        row.prev_hash = previous;
        row.hash = V.hashRow(row);
        previous = row.hash;
      }
      bundle.anchor = previous;
      return bundle;
    };
    const mutate = (label, edit, rows) => values.forEach((value, j) => {
      const copy = V.deepCopy(base);
      edit(copy, value);
      const tag = `${name} ${label} = ${typeof value === 'bigint' ? value + 'n' : JSON.stringify(value)} #${j}`;
      add(tag, V.canonicalJson(copy));
      if (rows) add(tag + ' rehashed', V.canonicalJson(rehash(copy)));
    });
    const set = (obj, key, value) => { if (value === undefined) delete obj[key]; else obj[key] = value; };
    for (const key of Object.keys(base)) mutate(key, (b, v) => set(b, key, v));
    for (const key of ['0', '1']) mutate(`prior_exact.${key}`, (b, v) => set(b.prior_exact, key, v));
    for (const key of ['p_low', 'p_high', 'alpha']) mutate(`prior_band.${key}`, (b, v) => set(b.prior_band, key, v));
    for (const r of [0, 2, 5]) {
      for (const key of Object.keys(base.rows[r])) mutate(`rows[${r}].${key}`, (b, v) => set(b.rows[r], key, v), true);
      for (const key of ['0', '1']) {
        mutate(`rows[${r}].likelihoods_exact.${key}`, (b, v) => set(b.rows[r].likelihoods_exact, key, v), true);
        mutate(`rows[${r}].posterior_exact.${key}`, (b, v) => set(b.rows[r].posterior_exact, key, v), true);
      }
      mutate(`rows[${r}].claim_summary.total`, (b, v) => set(b.rows[r].claim_summary, 'total', v), true);
      mutate(`rows[${r}].policy_channels.L0`, (b, v) => set(b.rows[r].policy_channels, 'L0', v), true);
    }
  }
  const raw = readFileSync(path.join(RECEIPTS, 'p066.json'), 'utf8');
  const jsonl = readFileSync(path.join(RECEIPTS, 'p066.jsonl'), 'utf8');
  add('empty', '');
  add('truncated', raw.slice(0, raw.length / 2));
  add('trailing data', raw + ' {}');
  add('NaN budget', raw.replace('"budget_bits": 1.25', '"budget_bits": NaN'));
  add('duplicate key', raw.replace('"budget_bits": 1.25', '"budget_bits": 1.25, "budget_bits": 1.25'));
  add('BOM', '\ufeff' + raw);
  add('top-level list', '[]');
  add('jsonl missing footer', jsonl.trim().split('\n').slice(0, -1).join('\n'));
  add('jsonl dropped row', jsonl.trim().split('\n').filter((_, i) => i !== 3).join('\n'));
  add('jsonl garbage line', jsonl + 'not json\n');
  add('integer budget', raw.replace('"budget_bits": 1.25', '"budget_bits": 1'));
  const py = python({ verify: cases.map((c) => [c.path, null]) }).verify;
  const codes = new Set();
  cases.forEach((c, i) => {
    const js = jsCheck(c.text);
    assertSameVerdict(js, py[i], c.label);
    codes.add(js.code || 'VERIFIED');
  });
  assert.ok(cases.length > 1800, `fuzz cases: ${cases.length}`);
  assert.ok(codes.size >= 20, `distinct verdicts exercised: ${[...codes].sort().join(',')}`);
});

test('docs/index.html stays a single offline file under 400 KB with no dashes or external loads', () => {
  assert.ok(Buffer.byteLength(HTML, 'utf8') <= 400 * 1024);
  assert.ok(!/[\u2013\u2014]/.test(HTML), 'em/en dash present');
  assert.ok(!/https?:\/\//i.test(HTML), 'external URL present');
  assert.ok(!/<(script|link|img|iframe|source|audio|video)\b[^>]*\b(src|href)\s*=/i.test(HTML), 'external asset tag present');
  assert.ok(!/@import|\bfetch\s*\(|XMLHttpRequest|WebSocket|EventSource|sendBeacon/.test(HTML), 'network API present');
  assert.ok(HTML.startsWith('<!-- SPDX-FileCopyrightText'), 'license header first');
});
