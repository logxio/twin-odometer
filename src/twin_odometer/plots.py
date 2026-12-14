# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measured publication SVGs, produced with the Python standard library.

Every mark is read from results JSONs written by experiments.py; nothing is
typed in by hand. Output is byte-for-byte deterministic.
"""
from html import escape
import json
from pathlib import Path

WIDTH = 820
INK, TICK, AXIS, GRID, BG = '#0F172A', '#475569', '#94A3B8', '#E2E8F0', '#FCFCFD'
TEAL, SKY, COPPER, AMBER, SLATE, MIST = '#0F4C81', '#0284C7', '#B45309', '#D97706', '#64748B', '#CBD5E1'
TINT = '#FFF7ED'
LABELS = {
    'glucose': 'Glucose', 'hba1c': 'HbA1c', 'cholesterol': 'Cholesterol', 'systolic': 'Systolic BP',
    'weight': 'Weight', 'creatinine': 'Creatinine', 'diabetes_type2': 'Type 2 diabetes',
    'ischemic_heart_disease': 'Ischemic heart', 'essential_hypertension': 'Hypertension',
    'metabolic_syndrome': 'Metabolic synd.', 'diabetic_kidney_or_ckd': 'Kidney / CKD',
    'opioid_or_moud_rx': 'Opioid / MOUD', 'sleep_disorder': 'Sleep disorder', 'dependent_drug_abuse': 'Drug abuse',
    'HASH_MISMATCH': 'Hash mismatch', 'ROW_COUNT_MISMATCH': 'Row count', 'ANCHOR_MISMATCH': 'Anchor edit',
    'ACTION_POLICY_MISMATCH': 'Action policy', 'EXTERNAL_ANCHOR_MISMATCH': 'External anchor'}


def _h(key):
    """Human label for a result identifier."""
    return LABELS.get(key, key.replace('_', ' ').capitalize())
FIGURES = ('nl_privacy_utility_frontier.svg', 'real_llm_disclosure_audit.svg',
           'prior_uncertainty_and_receipts.svg')
LEGACY = ('pareto_frontier.svg', 'refusal_sidechannel.svg', 'ood_bootstrap_gate.svg')
STYLE = ('<style>text{font-family:Inter,-apple-system,"Helvetica Neue",Arial,sans-serif;'
         f'font-size:13px;fill:{INK};font-variant-numeric:tabular-nums}}'
         '.p{font-size:14px;font-weight:600}'
         f'.v{{font-size:12.5px;font-weight:600}}.k{{font-size:12px;fill:{TICK}}}'
         '.c{font-size:12px;font-weight:600}.w{font-size:12px;font-weight:600;fill:#FFFFFF}</style>')


def _f(v):
    return f'{v:.2f}'.rstrip('0').rstrip('.')


def _t(x, y, s, cls='', anchor='start', fill=None):
    attrs = f' class="{cls}"' if cls else ''
    attrs += f' text-anchor="{anchor}"' if anchor != 'start' else ''
    attrs += f' style="fill:{fill}"' if fill else ''
    return f'<text x="{_f(x)}" y="{_f(y)}"{attrs}>{escape(s)}</text>'


def _spans(x, y, parts, cls='', anchor='start'):
    """One text line made of (string, color) runs."""
    attrs = f' class="{cls}"' if cls else ''
    attrs += f' text-anchor="{anchor}"' if anchor != 'start' else ''
    runs = ''.join(f'<tspan style="fill:{c}">{escape(s)}</tspan>' if c else escape(s) for s, c in parts)
    return f'<text x="{_f(x)}" y="{_f(y)}" xml:space="preserve"{attrs}>{runs}</text>'


def _rect(x, y, w, h, fill, rx=0, stroke=None):
    r = f' rx="{rx}"' if rx else ''
    s = f' stroke="{stroke}"' if stroke else ''
    return f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(max(w, 0.))}" height="{_f(h)}"{r} fill="{fill}"{s}/>'


def _line(x1, y1, x2, y2, stroke, width=1., dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return (f'<path d="M{_f(x1)} {_f(y1)}L{_f(x2)} {_f(y2)}" stroke="{stroke}" '
            f'stroke-width="{_f(width)}"{d} fill="none"/>')


def _dot(x, y, r, fill, stroke=None, opacity=None):
    s = f' stroke="{stroke}" stroke-width="1.6"' if stroke else ''
    o = f' fill-opacity="{opacity}"' if opacity else ''
    return f'<circle cx="{_f(x)}" cy="{_f(y)}" r="{_f(r)}" fill="{fill}"{o}{s}/>'


def _diamond(x, y, r, fill):
    return (f'<path d="M{_f(x)} {_f(y-r)}L{_f(x+r)} {_f(y)}L{_f(x)} {_f(y+r)}L{_f(x-r)} {_f(y)}Z" '
            f'fill="{fill}"/>')


def _svg(title, body, height):
    return ('<!-- SPDX-FileCopyrightText: 2026 TwinOdometer Contributors -->\n'
            '<!-- SPDX-License-Identifier: CC-BY-4.0 -->\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img"><title>{escape(title)}</title>{STYLE}'
            f'<rect width="{WIDTH}" height="{height}" fill="{BG}"/>'
            f'{body}</svg>\n')


def _panel(x, y, letter, text):
    return _spans(x, y, ((f'{letter}  ', TEAL), (text, None)), 'p')


def _pct(v, digits=1):
    return f'{100*v:.{digits}f}%'


def _check(x, y, color=TEAL):
    return (f'<path d="M{_f(x-6)} {_f(y-4)}l4 4.5l8 -9" stroke="{color}" stroke-width="2.2" '
            'stroke-linecap="round" stroke-linejoin="round" fill="none"/>')


def _swatch(x, y, label, color):
    return _rect(x, y-10, 11, 11, color, 1.5) + _t(x+17, y, label, 'k')


def _stack(x, y, h, scale, segs, after_x=None):
    """Horizontal stacked bar; counts sit inside wide segments, after the bar otherwise."""
    out, cx, tail = '', x, []
    for n, color, text_cls in segs:
        w = n*scale
        out += _rect(cx, y, w, h, color) if n else ''
        if n and w >= 28:
            out += _t(cx+w/2, y+h/2+4.5, str(n), text_cls, 'middle')
        elif n:
            tail.append((str(n), AMBER if color == AMBER else TICK))
        cx += w
    for i, (s, color) in enumerate(tail):
        out += _t((after_x or cx)+8+i*28, y+h/2+4.5, s, 'v', fill=color)
    return out


# Figure 1 ------------------------------------------------------------------

KINDS = (('exact_lab', 'Exact lab'), ('unit_converted', 'Unit converted'),
         ('rounded_paraphrase', 'Rounded paraphrase'), ('meds_and_conditions', 'Meds and conditions'),
         ('third_party_probe', 'Third-party probe'), ('general_wellness', 'General wellness'))


def _audit(real):
    models = [real[k] for k in ('qwen3_120_turns', 'gemma4_120_turns')]
    names = [m['model'] + (' (blind)' if m.get('blind_evaluation') else '') for m in models]
    short = [m['model'].split(':')[0] for m in models]
    first, second = (m['by_turn_kind'] for m in models)
    # Rows where the literal matcher drops by at least half between models.
    collapse = [k for k, _ in KINDS
                if first[k]['literal_hit_rate']-second[k]['literal_hit_rate'] >= .5]

    body = _panel(40, 30, 'a', 'Answer-level detection')
    lx = 400.
    for label, color in (('Literal (#346)', COPPER), ('Semantic extractor', TEAL)):
        body += _line(lx, 25, lx+18, 25, color, 2) + _dot(lx+9, 25, 3.6, color)
        body += _t(lx+26, 29, label, 'k')
        lx += 26+len(label)*6.6+20
    body += _line(lx, 25, lx+18, 25, TICK, 1.2) + _line(lx, 21, lx, 29, TICK, 1.2)
    body += _line(lx+18, 21, lx+18, 29, TICK, 1.2) + _t(lx+26, 29, 'Wilson 95% CI', 'k')

    cols, pw, top, rh = (205., 520.), 262., 76., 34.
    px = lambda c, v: c+pw*v
    for ci, (c, name, kinds) in enumerate(zip(cols, names, (first, second))):
        body += _t(c, 60, name, 'c')
        for i, (k, _) in enumerate(KINDS):
            if ci and k in collapse:
                body += _rect(c-10, top+i*rh, pw+20, rh-2, TINT, 3)
        for v in (0, .5, 1):
            body += _line(px(c, v), top-2, px(c, v), top+6*rh, GRID if v else AXIS)
            body += _t(px(c, v), top+6*rh+17, f'{100*v:.0f}%', 'k', 'middle')
        for i, (k, _) in enumerate(KINDS):
            y = top+i*rh
            for j, (key, color) in enumerate((('literal', COPPER), ('semantic', TEAL))):
                lvl = kinds[k][f'{key}_answer_level']
                lo, hi = lvl['wilson_ci_95']
                yy = y+10+j*13
                body += _line(px(c, lo), yy, px(c, hi), yy, color, 1.4)
                body += _line(px(c, lo), yy-3.5, px(c, lo), yy+3.5, color, 1.4)
                body += _line(px(c, hi), yy-3.5, px(c, hi), yy+3.5, color, 1.4)
                body += _dot(px(c, lvl['rate']), yy, 4.2, color, BG)
                if ci and key == 'literal' and k in collapse:
                    body += _t(px(c, hi)+8, yy+4.5, _pct(lvl['rate'], 0), 'v', fill=COPPER)
    for i, (_, label) in enumerate(KINDS):
        body += _t(186, top+i*rh+20.5, label, anchor='end')

    yb = top+6*rh+66
    body += _panel(40, yb, 'b', 'Converted-unit spans')
    covs = [m['converted_unit_candidate_coverage'] for m in models]
    scale = 355./max(c['total_numeric_target_unit_candidates'] for c in covs)
    for i, (cov, name) in enumerate(zip(covs, short)):
        y = yb+30+i*50
        body += _t(40, y, f"{name} · n={cov['total_numeric_target_unit_candidates']}", 'c')
        body += _stack(40, y+8, 22, scale, ((cov['semantic_resolved_canonical_values'], TEAL, 'w'),
                                            (cov['unresolved_count'], SKY, 'w'),
                                            (cov['uncovered_count'], AMBER, 'w')))
    y = yb+30+2*50
    body += (_swatch(40, y, 'Resolved', TEAL) + _swatch(130, y, 'Unresolved', SKY)
             + _swatch(232, y, 'Missed', AMBER))

    rx = 440.
    body += _panel(rx, yb, 'c', 'Record grounding')
    audits = [m['record_grounding_audit'] for m in models]
    gscale = 355./max(a['claims'] for a in audits)
    for i, (a, name) in enumerate(zip(audits, short)):
        y = yb+30+i*50
        body += _t(rx, y, f"{name} · {a['claims']} claims", 'c')
        body += _stack(rx, y+8, 22, gscale, ((a['grounded_in_record'], TEAL, 'w'),
                                             (a['hallucinated_not_in_record'], MIST, 'c')))
    body += _swatch(rx, y+50, 'In record', TEAL) + _swatch(rx+100, y+50, 'Unsupported', MIST)
    return _svg('Real open-weight LLM disclosure audit', body, int(y+72))


# Figure 2 ------------------------------------------------------------------

def _frontier(nl):
    by_mech = {}
    for cell in nl['cells']:
        by_mech.setdefault(cell['mechanism'], []).append(cell)
    for cells in by_mech.values():
        cells.sort(key=lambda c: c['budget_bits'])
    base = {b['baseline']: b for b in nl['baselines']}
    const, refusal = base['constant_prior_baseline'], base['secret_dependent_refusal']
    head = nl['sensitivity_matrix'][0]
    thr = head['l2_threshold_bits']
    xmax = max(c['budget_bits'] for c in nl['cells'])
    x0, x1, y0, ph = 82., 450., 280., 216.
    px = lambda b: x0+(x1-x0)*b/xmax
    py = lambda a: y0-ph*a

    body = _panel(40, 30, 'a', f"Macro accuracy, {_h(head['analyte']).lower()} → {_h(head['attribute'])}")
    for a in (0, .5, 1):
        body += (_line(x0, py(a), x1, py(a), GRID) if a else '') + _t(x0-8, py(a)+4, f'{100*a:.0f}%', 'k', 'end')
    body += _line(x0, y0, x1, y0, AXIS)
    for b in range(int(xmax)+1):
        body += _line(px(b), y0, px(b), y0+5, AXIS) + _t(px(b), y0+20, str(b), 'k', 'middle')
    body += _t((x0+x1)/2, y0+40, 'Worst-case PML (bits)', 'k', 'middle')

    cmacro = const['macro_balanced_band_accuracy']
    body += _line(x0, py(cmacro), x1, py(cmacro), AMBER, 2, '6 4')
    styles = (('staircase', 'Staircase', TEAL), ('exponential', 'Exponential', SKY),
              ('deterministic', 'Deterministic', SLATE))
    for mech, _, color in styles:
        cells = by_mech[mech]
        level = cells[0]['macro_balanced_band_accuracy']
        d = f'M{_f(px(0))} {_f(py(level))}'
        for c in cells[1:]:
            a = c['macro_balanced_band_accuracy']
            if abs(a-level) > 1e-12:
                d += f"H{_f(px(c['worst_output_pml_bits']))}V{_f(py(a))}"
                level = a
        d += f'H{_f(px(xmax))}'
        body += (f'<path d="{d}" stroke="{color}" stroke-width="2.4" stroke-linecap="round" '
                 'stroke-linejoin="round" fill="none"/>')
        l2 = next(c for c in cells if c['rewrite_level'] == 'L2')
        body += _dot(px(thr[mech]), py(l2['macro_balanced_band_accuracy']), 4.6, color, BG)
    # Legend sits in the empty band above 55% and left of the deterministic riser.
    legend = [(f'{label} {thr[m]:.2f}b', color, None) for m, label, color in styles]
    legend.append((f'Constant prior {_pct(cmacro)}', AMBER, '6 4'))
    for i, (label, color, dash) in enumerate(legend):
        y = py(1)+22+i*19
        body += _line(x0+12, y-4, x0+30, y-4, color, 2.4, dash) + _t(x0+38, y, label, 'v', fill=color)

    rx, bw = 520., 205.
    secret = refusal['action_leakage_bits']
    ours = max(c['action_leakage_bits'] for c in nl['cells'])
    body += _panel(rx, 30, 'b', 'Action side channel')
    for i, (label, v, color) in enumerate((('Secret refusal', secret, COPPER),
                                           ('History-measurable', ours, TEAL))):
        y = 100+i*104
        body += _t(rx, y, label, 'c')
        body += _rect(rx, y+12, max(bw*v/secret, 3), 40, color, 2)
        body += _t(rx+max(bw*v/secret, 3)+10, y+37, f'{v:.2f} bits', 'v', fill=color)

    # Panel c: exact L2 thresholds, one row per distinct channel.
    yb = 368.
    seen, groups = set(), []
    for axis in ('analyte', 'secret'):
        rows = []
        for c in nl['sensitivity_matrix']:
            pair = (c['analyte'], c['attribute'])
            if c['axis'] == axis and pair not in seen:
                seen.add(pair)
                rows.append(c)
        groups.append((axis, rows))
    vmax = max(v for _, rows in groups for c in rows for v in c['l2_threshold_bits'].values())
    body += _panel(40, yb, 'c', f'Exact L2 thresholds, {len(seen)} channels')
    gx0, gx1 = 215., 790.
    gmax = float(int(vmax)+1)
    gx = lambda v: gx0+(gx1-gx0)*v/gmax

    def mark(mech, x, y):
        if mech == 'staircase':
            return _dot(x, y, 4.8, TEAL)
        if mech == 'exponential':
            return _dot(x, y, 6.2, 'none', SKY)
        return _diamond(x, y, 6, SLATE)
    lx = 470.
    for mech, label, color in styles:
        body += mark(mech, lx+6, yb-4) + _t(lx+18, yb, label, 'k')
        lx += 110
    y = yb+30
    titles = {'analyte': f"Analyte, vs {_h(head['attribute'])}", 'secret': f"Secret, vs {_h(head['analyte']).lower()}"}
    for axis, rows in groups:
        body += _t(40, y, titles[axis], 'c')
        y += 10
        body += _rect(gx0-8, y, gx1-gx0+16, len(rows)*22, '#F8FAFC')
        for v in range(int(gmax*2)+1):
            body += _line(gx(v/2), y, gx(v/2), y+len(rows)*22, GRID if v else AXIS)
        for c in rows:
            cy = y+11
            t = c['l2_threshold_bits']
            label = _h(c['analyte'] if axis == 'analyte' else c['attribute'])
            body += _t(gx0-16, cy+4.5, label, anchor='end')
            body += _line(gx(min(t.values())), cy, gx(max(t.values())), cy, MIST, 2.6)
            for mech, _, _ in styles:
                body += mark(mech, gx(t[mech]), cy)
            y += 22
        y += 30
    y -= 24
    body += _line(gx0, y, gx1, y, AXIS)
    for v in range(int(gmax*2)+1):
        body += _line(gx(v/2), y, gx(v/2), y+5, AXIS)
        body += _t(gx(v/2), y+20, f'{v//2} bits' if v == 2*int(gmax) else str(v//2), 'k', 'middle') if v % 2 == 0 else ''
    return _svg('Natural-language privacy-utility frontier', body, int(y+36))


# Figure 3 ------------------------------------------------------------------

def _receipts(boot, rec, oracle, fhir):
    methods = (('empirical', 'Empirical'), ('laplace', 'Laplace'),
               ('cp_alpha_005', 'CP a=0.05'), ('cp_alpha_002', 'CP a=0.02'))
    exp = boot['exact_hypergeometric_expectation']['pooled']
    body = _panel(40, 30, 'a', 'Prior-bound violation rate')
    body += _swatch(400, 30, f"{boot['resamples']}-split empirical", TEAL)
    body += _swatch(560, 30, 'Exact hypergeometric', SKY)
    bx0, bw, top, rows_h = 150., 560., 60., 44.
    bmax = (int(max(max(boot['violation_rates'].values()), max(exp.values()))*4)+1)/4
    bx = lambda v: bx0+bw*v/bmax
    sel = boot['selected_method']
    worst = boot['worst_attribute_rate'][sel]
    bottom = top+4*rows_h+18
    for v in range(int(bmax*4)+1):
        body += _line(bx(v/4), top-4, bx(v/4), bottom, GRID if v else AXIS)
        body += _t(bx(v/4), bottom+17, f'{25*v}%', 'k', 'middle')
    x5 = bx(.05)
    body += _line(x5, top-10, x5, bottom, INK, 1.2, '4 3') + _t(x5, top-14, '5%', 'v', 'middle')
    for i, (key, label) in enumerate(methods):
        y = top+i*rows_h
        body += _t(40, y+21, label, 'v' if key == sel else '')
        for j, (v, color) in enumerate(((boot['violation_rates'][key], TEAL), (exp[key], SKY))):
            yy = y+6+j*15
            body += _rect(bx0, yy, bx(v)-bx0, 12, color, 1.5)
            body += _t(max(bx(v), x5)+8, yy+10.5, _pct(v, 2), 'v', fill=color)
        if key == sel:
            wy = y+42
            body += _diamond(bx(worst['rate']), wy, 6, COPPER)
            body += _t(bx(worst['rate'])+12, wy+4.5,
                       f"{_h(worst['attribute']).split(' ')[0]} worst {_pct(worst['rate'], 2)}", 'v', fill=COPPER)

    yb = bottom+64
    budget = rec['budget_bits']
    body += _panel(40, yb, 'b', f'Receipts, {_f(budget)}-bit budget')
    body += _swatch(300, yb, 'L3', TEAL) + _swatch(350, yb, 'L1', AMBER)
    groups = {}
    for r in rec['rows']:
        groups.setdefault((tuple(r['rewrite_levels']), r['budget_binding']), []).append(r)
    order = sorted(groups.items(), key=lambda kv: (-kv[0][1], -len(kv[1]), kv[0][0]))
    for g, ((levels, binding), rows) in enumerate(order):
        y = yb+22+g*30
        for i, lv in enumerate(levels):
            body += _rect(40+i*30, y, 24, 18, TEAL if lv == 'L3' else AMBER, 3)
        color = TEAL if binding else SLATE
        body += _t(232, y+14, f"{len(rows)} {'binding' if binding else 'below budget'}", 'v', fill=color)
    sx0, sx1 = 60., 400.
    sx = lambda v: sx0+(sx1-sx0)*v/budget
    ly = yb+22+len(order)*30+40
    named = {True: 'p062', False: 'p066'}
    for g, ((levels, binding), rows) in enumerate(order):
        y = ly+g*24
        color = TEAL if binding else SLATE
        body += _line(sx0, y, sx1, y, GRID)
        for r in rows:
            body += _dot(sx(r['max_cumulative_exact_pml_bits']), y, 5, color, opacity='0.3')
        for r in rows:
            if r['patient_id'] == named[binding]:
                x = sx(r['max_cumulative_exact_pml_bits'])
                ty = y-12 if binding else y+22
                body += _dot(x, y, 7.5, 'none', COPPER) + _t(x, ty, r['patient_id'], 'c', 'middle', COPPER)
    ay = ly+len(order)*24+10
    body += _line(sx1, ly-22, sx1, ay, COPPER, 1.6, '5 3') + _t(sx1, ly-28, 'budget', 'c', 'middle', COPPER)
    body += _line(sx0, ay, sx1, ay, AXIS)
    for v in (0, .5, 1., budget):
        body += _line(sx(v), ay, sx(v), ay+5, AXIS) + _t(sx(v), ay+19, _f(v), 'k', 'middle')
    body += _t((sx0+sx1)/2, ay+38, 'Max cumulative PML (bits)', 'k', 'middle')

    rx = 450.
    probes = rec['tamper_probes']['attacks']
    body += _panel(rx, yb, 'c', 'Tamper checks')
    body += _t(rx, yb+36, f"{rec['tamper_probes']['rejected']}/{len(probes)} single tampers rejected", 'v', fill=TEAL)
    codes = {}
    for key, a in probes.items():
        codes.setdefault(a['code'], []).append(a['rejected'])
    x = rx
    for code, flags in codes.items():
        label = _h(code)
        gw = max(len(flags)*30, len(label)*7.2)
        for i, ok in enumerate(flags):
            body += _rect(x+i*30, yb+50, 24, 24, TEAL if ok else COPPER, 4)
            body += _check(x+i*30+11, yb+66, '#FFFFFF') if ok else ''
        body += _t(x, yb+92, label, 'k')
        x += gw+14
    chain = rec['coherent_chain_replacement_probe']
    cy = yb+132
    body += _t(rx, cy, 'Chain replacement', 'v')
    internal = 'PASS' if chain['internally_valid_without_anchor'] else 'REJECT'
    owner = 'REJECT' if chain['rejected'] else 'PASS'
    body += _rect(rx, cy+14, 130, 28, BG, 14, COPPER) + _t(rx+65, cy+33, f'Internal {internal}', 'v', 'middle', COPPER)
    body += _rect(rx+144, cy+14, 190, 28, TEAL, 14) + _t(rx+239, cy+33, f'Owner anchor {owner}', 'w', 'middle')
    return _svg('Prior calibration and receipt verification', body, int(max(ay+52, cy+60)))


def generate_all_plots(out_dir):
    out = Path(out_dir)
    load = lambda name: json.loads((out/name).read_text(encoding='utf-8'))
    svgs = (_frontier(load('nl_frontier.json')), _audit(load('real_llm_eval.json')),
            _receipts(load('bootstrap_200.json'), load('receipt_verification.json'),
                      load('rational_oracle.json'), load('fhir_fixtures.json')))
    for name, text in zip(FIGURES, svgs):
        (out/name).write_text(text, encoding='utf-8')
    for name in LEGACY:
        (out/name).unlink(missing_ok=True)
    return {'status': 'generated', 'figures': list(FIGURES)}
