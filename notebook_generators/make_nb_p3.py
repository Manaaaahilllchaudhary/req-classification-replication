import json, sys

P2NB = json.load(open('/home/claude/datasets/Notebook_Topic1_Phase2.ipynb'))
S = lambda i: ''.join(P2NB['cells'][i]['source'])
NEWDOM = json.load(open('/home/claude/work/newdom_b64.json'))

cells = []
def _src(s):
    L = s.strip('\n').split('\n'); return [l + '\n' for l in L[:-1]] + [L[-1]]
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': _src(s)})
def code(s, tag=None):
    cells.append({'cell_type': 'code', 'metadata': ({'tags': [tag]} if tag else {}),
                  'execution_count': None, 'outputs': [], 'source': _src(s)})

md(r"""
# Topic 1: Phase 3 (Top-venue experiments), Llama-3.2-3B-Instruct
Model **wahi** hai. Phase 1 aur Phase 2 ki files ko ye notebook **nahi chhedta**; sab kuch `topic1_llama/phase3` mein save hota hai.
Saare datasets **notebook ke andar** hain, kuch download nahi karna.

| Part | Kya | Kyun (reviewer ka sawal) | Waqt (T4) |
|---|---|---|---|
| A | **2 naye domains**: PURE requirements (374) + GitHub issue reports (185 labeled, 500 unlabeled) → ZS, definitions, PROMISE examples, SBD, **SBD+**, **DEF-SBD+** | "SBD+ sirf StackOverflow par?" | ~30–45 min |
| B | NFR-SO (14,434): **definitions + SBD+** | Dono findings ek saath | ~45–60 min |
| C | **SBD+ ablations** (3,000 subset): agreement, rounds 1/2/3, bank size 5/10/20/40 | "SBD+ ka kaun sa hissa kaam karta hai?" | ~45–60 min |
| D | Definitions on **FR-NFR + SecReq** (5 seeds + 10-fold) | "Definitions sirf MC-NFR par?" | ~15–20 min |
| E | **Label-free baseline**: embedding zero-shot (LLM ke baghair) har dataset par | "Purane label-free tareeqon se muqabla?" | ~2 min |
| F | Saari tables + statistics → `phase3_results.zip` | | ~3 min |

**Runtime → Change runtime type → T4 GPU → Save**, phir **Runtime → Run all**. Ruk jaye → dobara **Run all** (jo ho chuka, skip hoga).
Aakhir mein `phase3_results.zip` download hogi → **Claude ko bhej dein.**

*Data sources:* PURE requirements (Ferrari et al., RE 2017) aur GitHub issues (Pérez-Verdejo et al., Programming and Computer Software, Springer, 2021), dono `github.com/quality-attributes/datasets` se (commit e9cb230).
""")

md("## 0. Setup"); code(S(2), 'colab')
md("## 1. Settings")
code(S(4) + r"""

P3   = f'{WORK}/phase3'
OUT3 = f'{P3}/results'
os.makedirs(OUT3, exist_ok=True)
RUN_SEC, RUN_TKC = False, False        # Phase 2 ke parts dobara nahi chalane
RUN_A, RUN_B, RUN_C, RUN_D = True, True, True, True
ABL_N = 3000                            # ablation subset size (NFR-SO test se, stratified)
""")
md("## 2. Data (PROMISE, NFR-SO, SecReq + 2 naye domains)")
code(S(6)); code(S(7))
code(r"""
import gzip, base64, io
NEWDOM_B64 = __NEWDOM__
def _csv(name): return pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(NEWDOM_B64[name]))))
QA_NAME = {'AVAILABILITY': 'Availability', 'FAULT TOLERANCE': 'Fault tolerance', 'MAINTAINABILITY': 'Maintainability',
           'PERFORMANCE': 'Performance', 'SCALABILITY': 'Scalability', 'SECURITY': 'Security', 'USABILITY': 'Usability'}
D_LABELS = ['Availability', 'Fault tolerance', 'Maintainability', 'Performance', 'Scalability', 'Security', 'Usability']
def _norm(t, n=None):
    t = re.sub(r'\s+', ' ', str(t)).strip()
    return ' '.join(t.split()[:n]) if n else t

qa = _csv('quality_attributes.csv')
pure = qa[qa['source'] != 'PROMISE'].copy()
pure['text'] = pure['text'].map(_norm); pure['label'] = pure['label'].map(QA_NAME)
pure = pure[~pure['text'].str.lower().isin(set(promise['text'].str.lower()))].drop_duplicates('text').reset_index(drop=True)

iss = _csv('issues.csv')
iss['text'] = iss['text'].map(lambda t: _norm(t, 120))        # lambi issues: pehle 120 words
iss['label'] = iss['label'].map(QA_NAME)                     # NONE -> NaN (unlabeled, sirf pool mein)
iss = iss[iss['text'].str.len() > 0].reset_index(drop=True)

d_src = promise[promise['class'].isin(['A', 'FT', 'MN', 'PE', 'SC', 'SE', 'US'])].copy()
d_src['label'] = d_src['class'].map(NAME); d_src = d_src[['text', 'label']].reset_index(drop=True)

DOMAINS = {
    'PURE':   dict(pool=pure[['text', 'label']], test=pure['label'].notna().values, k=10),
    'Issues': dict(pool=iss[['text', 'label']], test=iss['label'].notna().values, k=10),
}
for n, D in DOMAINS.items():
    print(n, '| pool', len(D['pool']), '| labeled test', int(D['test'].sum()),
          D['pool'].loc[D['test'], 'label'].value_counts().to_dict())
""".replace('__NEWDOM__', json.dumps(NEWDOM, indent=1)))

md("## 3. Prompts (base paper + definitions)")
code(S(9)); code(S(10))
code(r"""
DEFS = dict(MC_DEFS)
DEFS.update({
    'Portability': 'the ease of moving or running the system on different platforms, devices, browsers or environments',
    'Functional': 'describes what the system should do: a function, behaviour, feature or service it must provide',
    'Non-functional': ('describes how well the system must work or a constraint on it: a quality such as performance, '
                       'security, usability or reliability, or a legal or operational constraint'),
    'Non-security': 'is not about security; it describes other functionality or quality aspects of the system',
})
def build_prompt_def(text, labels, examples):
    d = task_desc(labels) + "\nClass definitions:\n" + "\n".join(f"- {l}: {DEFS[l]}" for l in labels)
    if not examples:
        return f"{d}\n\nRequirement: {text}\nClass →"
    ex = "\n".join(f"Requirement {j + 1}: {t}\nClass → {l}" for j, (t, l) in enumerate(examples))
    return f"{d}\nHere are some examples:\n{ex}\n\nNow classify: {text}\nClass →"
print(build_prompt_def("The system shall be available 24/7.", D_LABELS, [])[:500])
""")

md("## 4. Model + embeddings"); code(S(12), 'gpu'); code(S(13), 'gpu')
md("## 5. Example selection + runner"); code(S(16)); code(S(17)); code(S(19))
code(r"""
from sklearn.model_selection import train_test_split, StratifiedKFold
def holdout_split(df, seed):
    idx, y = np.arange(len(df)), df['label'].values
    trval, te = train_test_split(idx, test_size=0.1, stratify=y, random_state=seed)
    tr, va = train_test_split(trval, test_size=1 / 9, stratify=y[trval], random_state=seed)
    return tr, te
def cv_splits(df):
    return list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=0).split(df, df['label']))

def make_bank(df_, lab_col, conf_col, ok_mask, labels, k):
    out = []
    for l in labels:
        c = df_[(df_[lab_col] == l) & ok_mask].sort_values(conf_col, ascending=False).head(k)
        if len(c) < 3:
            c = df_[df_[lab_col] == l].sort_values(conf_col, ascending=False).head(k)
        out.append(c)
    return pd.concat(out)

def as_pool(bank, col):
    return bank[['text', col]].rename(columns={col: 'label'}).reset_index(drop=True)

def named_jobs(ctx, pairs):
    # pairs: [(record_name, selection_method)]; 'DEF-' prefix wala naam definitions prompt use karta hai
    return [(name, g, 'p', prompt_for(name if name.startswith('DEF-') else 'X', ctx.test.at[g, 'text'], ctx.labels,
                                     ctx.examples(sel, g)))
            for name, sel in pairs for g in ctx.test.index]

def label_pool(tag, P, labels, k):
    # SBD pipeline: ZS, reversed-order ZS, Bank-0/1, round 2, Bank-2
    f = lambda s: f'{tag}_{s}.jsonl'
    d1 = run_jobs(f('pool_ZS'), [('ZS', g, 'p', build_prompt(P.at[g, 'text'], labels, [])) for g in P.index], labels, f'{os.path.basename(tag)} pool ZS')
    REV = labels[::-1]
    d2 = run_jobs(f('pool_ZSrev'), [('ZSrev', g, 'p', build_prompt(P.at[g, 'text'], REV, [])) for g in P.index], REV, f'{os.path.basename(tag)} pool ZSrev')
    P = P.copy()
    A1 = np.array([d1[('ZS', g, 'p')]['p'] for g in P.index]); A2 = np.array([d2[('ZSrev', g, 'p')]['p'] for g in P.index])[:, ::-1]
    P['l1'] = [labels[i] for i in A1.argmax(1)]; P['l2'] = [labels[i] for i in A2.argmax(1)]
    P['c1'] = A1.max(1); P['c12'] = (A1.max(1) + A2[np.arange(len(A2)), A1.argmax(1)]) / 2; P['agree'] = P['l1'] == P['l2']
    allok = pd.Series(True, index=P.index)
    bank0 = make_bank(P, 'l1', 'c1', allok, labels, k)
    bank1 = make_bank(P, 'l1', 'c12', P['agree'], labels, k)
    ctx = Ctx2(as_pool(bank1, 'l1'), P, labels, 1, 0, exclude_same=True)
    d3 = run_jobs(f('pool_round2'), named_jobs(ctx, [('R2', 'SBD+')]), labels, f'{os.path.basename(tag)} pool round 2')
    A3 = np.array([d3[('R2', g, 'p')]['p'] for g in P.index])
    P['l3'] = [labels[i] for i in A3.argmax(1)]; P['c3'] = A3.max(1)
    bank2 = make_bank(P, 'l3', 'c3', (P['l3'] == P['l1']) & P['agree'], labels, k)
    return P, {'Bank-0 (SBD)': (bank0, 'l1'), 'Bank-1 (agreement)': (bank1, 'l1'), 'Bank-2 (SBD+)': (bank2, 'l3')}, d1

def purity_rows(name, banks, labels):
    rows = []
    for bn, (b, col) in banks.items():
        lab = b[b['label'].notna()]
        r = {'dataset': name, 'bank': bn, 'size': len(b), 'with_gold_label': len(lab),
             'purity_all': round(float((lab[col] == lab['label']).mean()), 3) if len(lab) else np.nan}
        for l in labels:
            bl = lab[lab[col] == l]; r[l] = round(float((bl['label'] == l).mean()), 2) if len(bl) else np.nan
        rows.append(r)
    return rows
""")

md(r"""
## 6. Part A: 2 naye domains (PURE requirements, GitHub issues) ⏳
Pool ke labels **kabhi use nahi hote** (sirf evaluation mein). Test item kabhi apna khud ka example nahi banta.
""")
code(r"""
PURITY = []
if RUN_A:
    for name, D in DOMAINS.items():
        tag = f'{P3}/{name}'; P = D['pool'].reset_index(drop=True); labels = D_LABELS
        Pl, banks, d1 = label_pool(tag, P, labels, D['k'])
        PURITY += purity_rows(name, banks, labels)
        test = P[D['test']]
        run_jobs(f'{tag}_test_DEFZS.jsonl', [('DEF-ZS', g, 'p', build_prompt_def(test.at[g, 'text'], labels, [])) for g in test.index], labels, f'{name} DEF-ZS')
        run_jobs(f'{tag}_test_SRC.jsonl', named_jobs(Ctx2(d_src, test, labels, 1, 0), [('SRC-SIM-BAL', 'SBD+')]), labels, f'{name} PROMISE examples')
        run_jobs(f'{tag}_test_SBD.jsonl', named_jobs(Ctx2(as_pool(banks['Bank-0 (SBD)'][0], 'l1'), test, labels, 1, 0, exclude_same=True),
                                                     [('SBD', 'SBD+')]), labels, f'{name} SBD')
        run_jobs(f'{tag}_test_SBDplus.jsonl', named_jobs(Ctx2(as_pool(banks['Bank-2 (SBD+)'][0], 'l3'), test, labels, 1, 0, exclude_same=True),
                                                         [('SBD+', 'SBD+'), ('DEF-SBD+', 'SBD+')]), labels, f'{name} SBD+')
    pd.DataFrame(PURITY).to_csv(f'{OUT3}/P3_bank_purity_new_domains.csv', index=False); display(pd.DataFrame(PURITY))
    print("✅ Part A complete")
""", 'gpu')

md("## 7. Part B: NFR-SO (14,434): definitions + SBD+ ⏳")
code(r"""
def nfrso_pool_state():
    # Phase 1/2 ki saved files se SBD+ ka state dobara banata hai (kuch naya nahi chalta)
    P = x_pool.copy().reset_index(drop=True)
    d1 = run_jobs(f'{WORK}/X_pool_ZS.jsonl', [('ZS', g, 'p', build_prompt(P.at[g, 'text'], X_LABELS, [])) for g in P.index], X_LABELS, 'NFR-SO pool ZS')
    REV = X_LABELS[::-1]
    d2 = run_jobs(f'{WORK}/phase2/X_pool_ZSrev.jsonl', [('ZSrev', g, 'p', build_prompt(P.at[g, 'text'], REV, [])) for g in P.index], REV, 'NFR-SO pool ZSrev')
    A1 = np.array([d1[('ZS', g, 'p')]['p'] for g in P.index]); A2 = np.array([d2[('ZSrev', g, 'p')]['p'] for g in P.index])[:, ::-1]
    P['l1'] = [X_LABELS[i] for i in A1.argmax(1)]; P['l2'] = [X_LABELS[i] for i in A2.argmax(1)]
    P['c1'] = A1.max(1); P['c12'] = (A1.max(1) + A2[np.arange(len(A2)), A1.argmax(1)]) / 2; P['agree'] = P['l1'] == P['l2']
    bank1 = make_bank(P, 'l1', 'c12', P['agree'], X_LABELS, BANK_PER_CLASS)
    ctx = Ctx2(as_pool(bank1, 'l1'), P, X_LABELS, 1, 0, exclude_same=True)
    d3 = run_jobs(f'{WORK}/phase2/X_pool_round2.jsonl', jobs_for(ctx, ['BANKLABEL']), X_LABELS, 'NFR-SO pool round 2')
    A3 = np.array([d3[('BANKLABEL', g, 'p')]['p'] for g in P.index])
    P['l3'] = [X_LABELS[i] for i in A3.argmax(1)]; P['c3'] = A3.max(1)
    return P, bank1

if RUN_B or RUN_C:
    XP, XBANK1 = nfrso_pool_state()
    XBANK2 = make_bank(XP, 'l3', 'c3', (XP['l3'] == XP['l1']) & XP['agree'], X_LABELS, BANK_PER_CLASS)
if RUN_B:
    run_jobs(f'{P3}/X_test_DEFZS.jsonl', [('DEF-ZS', g, 'p', build_prompt_def(x_test.at[g, 'text'], X_LABELS, [])) for g in x_test.index],
             X_LABELS, 'NFR-SO DEF-ZS')
    run_jobs(f'{P3}/X_test_DEFSBDplus.jsonl', named_jobs(Ctx2(as_pool(XBANK2, 'l3'), x_test, X_LABELS, 1, 0), [('DEF-SBD+', 'SBD+')]),
             X_LABELS, 'NFR-SO DEF-SBD+')
    print("✅ Part B complete")
""", 'gpu')

md(r"""
## 8. Part C: SBD+ ablations (NFR-SO, 3,000 stratified subset) ⏳
| Variant | Bank |
|---|---|
| SBD | ZS confidence, top-20 (Phase 1) |
| +agreement | do prompts agree, top-20 |
| +round 2 (no agreement) | round 2 Bank-0 se, top-20 |
| **SBD+** | agreement + round 2, top-20 (Phase 2) |
| +round 3 | SBD+ bank se teesra round |
| SBD+ k=5/10/40 | bank size per class |
""")
code(r"""
if RUN_C:
    _, sub = train_test_split(np.arange(len(x_test)), test_size=ABL_N, stratify=x_test['label'], random_state=7)
    XS = x_test.iloc[np.sort(sub)]
    bank0 = make_bank(XP, 'l1', 'c1', pd.Series(True, index=XP.index), X_LABELS, BANK_PER_CLASS)
    # round 2 baghair agreement ke
    ctx = Ctx2(as_pool(bank0, 'l1'), XP, X_LABELS, 1, 0, exclude_same=True)
    dn = run_jobs(f'{P3}/X_pool_round2_noagree.jsonl', named_jobs(ctx, [('R2N', 'SBD+')]), X_LABELS, 'Ablation: round 2 (no agreement)')
    An = np.array([dn[('R2N', g, 'p')]['p'] for g in XP.index]); XP['l3n'] = [X_LABELS[i] for i in An.argmax(1)]; XP['c3n'] = An.max(1)
    bank_r2n = make_bank(XP, 'l3n', 'c3n', XP['l3n'] == XP['l1'], X_LABELS, BANK_PER_CLASS)
    # round 3
    ctx = Ctx2(as_pool(XBANK2, 'l3'), XP, X_LABELS, 1, 0, exclude_same=True)
    d4 = run_jobs(f'{P3}/X_pool_round3.jsonl', named_jobs(ctx, [('R3', 'SBD+')]), X_LABELS, 'Ablation: round 3')
    A4 = np.array([d4[('R3', g, 'p')]['p'] for g in XP.index]); XP['l4'] = [X_LABELS[i] for i in A4.argmax(1)]; XP['c4'] = A4.max(1)
    bank_r3 = make_bank(XP, 'l4', 'c4', (XP['l4'] == XP['l3']) & XP['agree'], X_LABELS, BANK_PER_CLASS)
    ok2 = (XP['l3'] == XP['l1']) & XP['agree']
    ABL_BANKS = {'ABL-agree': (XBANK1, 'l1'), 'ABL-r2-noagree': (bank_r2n, 'l3n'), 'ABL-r3': (bank_r3, 'l4'),
                 'ABL-k5': (make_bank(XP, 'l3', 'c3', ok2, X_LABELS, 5), 'l3'), 'ABL-k10': (make_bank(XP, 'l3', 'c3', ok2, X_LABELS, 10), 'l3'),
                 'ABL-k40': (make_bank(XP, 'l3', 'c3', ok2, X_LABELS, 40), 'l3')}
    for nm, (b, col) in ABL_BANKS.items():
        run_jobs(f'{P3}/X_abl_{nm}.jsonl', named_jobs(Ctx2(as_pool(b, col), XS, X_LABELS, 1, 0), [(nm, 'SBD+')]), X_LABELS, f'Ablation {nm}')
    ABL_PUR = purity_rows('NFR-SO', {**{'ABL-SBD (Bank-0)': (bank0, 'l1'), 'ABL-SBD+ (Bank-2, k=20)': (XBANK2, 'l3')}, **ABL_BANKS}, X_LABELS)
    pd.DataFrame(ABL_PUR).to_csv(f'{OUT3}/P3_ablation_bank_purity.csv', index=False); display(pd.DataFrame(ABL_PUR))
    print("✅ Part C complete")
""", 'gpu')

md("## 9. Part D: Definitions on FR-NFR + SecReq ⏳")
code(r"""
if RUN_D:
    for task in ['FR-NFR', 'Sec']:
        if task not in TASKS: continue
        T = TASKS[task]; df, labels = T['df'], T['labels']
        for s in SEEDS:
            tr, te = holdout_split(df, s); ctx = Ctx2(df.iloc[tr], df.iloc[te], labels, T['per_class'], s)
            run_jobs(f'{P3}/{task}_A_seed{s}.jsonl', jobs_for(ctx, ['DEF-ZS', 'DEF-SIM5']), labels, f'{task} A seed{s}')
        for fold, (tr, te) in enumerate(cv_splits(df)):
            ctx = Ctx2(df.iloc[tr], df.iloc[te], labels, T['per_class'], 1000 + fold)
            run_jobs(f'{P3}/{task}_B_fold{fold}.jsonl', jobs_for(ctx, ['DEF-ZS', 'DEF-SIM5']), labels, f'{task} B fold{fold}')
    print("✅ Part D complete")
""", 'gpu')

md("## 10. Part E: Label-free baseline (embedding zero-shot, LLM ke baghair)")
code(r"""
def emb_zs(texts, labels):
    E = embed(list(texts)); L = embed([f"{l}: {DEFS[l]}" for l in labels])
    return np.array([labels[i] for i in (E @ L.T).argmax(1)])
EMB = {}
for task in ['FR-NFR', 'MC-NFR', 'Sec']:
    if task in TASKS: EMB[task] = (TASKS[task]['df']['label'].values, emb_zs(TASKS[task]['df']['text'], TASKS[task]['labels']), TASKS[task]['labels'])
EMB['NFR-SO'] = (x_test['label'].values, emb_zs(x_test['text'], X_LABELS), X_LABELS)
for name, D in DOMAINS.items():
    t = D['pool'][D['test']]; EMB[name] = (t['label'].values, emb_zs(t['text'], D_LABELS), D_LABELS)
print({k: round(f1_score(y, p, labels=l, average='macro', zero_division=0), 4) for k, (y, p, l) in EMB.items()}
      if 'f1_score' in dir() else 'ok')
""")

md("## 11. Part F: Results, statistics, zip")
code(S(30))
code(r"""
def table_from(y, P_by_m, labels, refs, B=500):
    XP_ = {m: (v if v.dtype.kind in 'UO' else to_lab(v, labels)) for m, v in P_by_m.items()}
    comps = [(m, r) for m in XP_ for r in refs if r in XP_ and m != r]
    raw = [mcnemar(y, XP_[a], XP_[b]) for a, b in comps]; adj = holm(raw) if raw else []
    pm = {c: (r, a) for c, r, a in zip(comps, raw, adj)}
    rows = []
    for m, p in XP_.items():
        lo, hi = boot_ci(y, p, labels, B=B)
        row = {'method': m, 'n': len(y), 'macro_f1': round(mf1(y, p, labels), 4), 'ci95': f'[{lo:.3f}, {hi:.3f}]',
               'weighted_f1': round(f1_score(y, p, labels=labels, average='weighted', zero_division=0), 4),
               'accuracy': round(accuracy_score(y, p), 4)}
        for r in refs:
            if (m, r) in pm: row[f'p_vs_{r}_holm'] = f'{pm[(m, r)][1]:.2e}'
        rows.append(row)
    pc = pd.DataFrame({m: f1_score(y, p, labels=labels, average=None, zero_division=0).round(3) for m, p in XP_.items()}, index=labels)
    pc['support'] = pd.Series(y).value_counts().reindex(labels).values
    return pd.DataFrame(rows), pc

ALL = {}
# ---- Part A tables
if RUN_A:
    for name, D in DOMAINS.items():
        tag = f'{P3}/{name}'; P = D['pool'].reset_index(drop=True); test = P[D['test']]; gs = test.index; y = test['label'].values
        d = recs(f'{tag}_pool_ZS.jsonl', f'{tag}_test_DEFZS.jsonl', f'{tag}_test_SRC.jsonl', f'{tag}_test_SBD.jsonl', f'{tag}_test_SBDplus.jsonl')
        PM = {'EMB-ZS (label-free baseline)': EMB[name][1]}
        for m in ['ZS', 'DEF-ZS', 'SRC-SIM-BAL', 'SBD', 'SBD+', 'DEF-SBD+']: PM[m] = probs(d, m, gs)
        PM['ENS(SBD+,DEF-SBD+)'] = (PM['SBD+'] + PM['DEF-SBD+']) / 2
        t, pc = table_from(y, PM, D_LABELS, ['ZS', 'SRC-SIM-BAL', 'SBD'])
        t.insert(0, 'dataset', name); ALL[name] = t
        t.to_csv(f'{OUT3}/P3_{name}.csv', index=False); pc.to_csv(f'{OUT3}/P3_{name}_per_class.csv')
        print(f'===== {name}'); display(t); display(pc)
# ---- Part B table
if RUN_B:
    gs = x_test.index; y = x_test['label'].values
    d = recs(f'{WORK}/X_test_ZS.jsonl', f'{WORK}/X_test_SRC.jsonl', f'{WORK}/X_test_SBD.jsonl', f'{WORK}/phase2/X2_test.jsonl',
             f'{P3}/X_test_DEFZS.jsonl', f'{P3}/X_test_DEFSBDplus.jsonl')
    PM = {'EMB-ZS (label-free baseline)': EMB['NFR-SO'][1]}
    for m in ['ZS', 'DEF-ZS', 'SRC-SIM-BAL', 'SBD', 'SBD+', 'DEF-SBD+']: PM[m] = probs(d, m, gs)
    PM['ENS(SBD+,DEF-SBD+)'] = (PM['SBD+'] + PM['DEF-SBD+']) / 2
    t, pc = table_from(y, PM, X_LABELS, ['ZS', 'SRC-SIM-BAL', 'SBD', 'SBD+'], B=200)
    t.insert(0, 'dataset', 'NFR-SO'); ALL['NFR-SO'] = t
    t.to_csv(f'{OUT3}/P3_NFR-SO.csv', index=False); pc.to_csv(f'{OUT3}/P3_NFR-SO_per_class.csv')
    print('===== NFR-SO'); display(t); display(pc)
if ALL:
    pd.concat(ALL.values()).to_csv(f'{OUT3}/P3_cross_domain_summary.csv', index=False)
""")
code(r"""
# ---- Part C ablation table
if RUN_C:
    gs = XS.index; y = XS['label'].values
    d = recs(f'{WORK}/X_test_ZS.jsonl', f'{WORK}/X_test_SBD.jsonl', f'{WORK}/phase2/X2_test.jsonl', *[f'{P3}/X_abl_{nm}.jsonl' for nm in ABL_BANKS])
    order = [('ZS', 'ZS'), ('SBD (Bank-0)', 'SBD'), ('+ agreement (Bank-1)', 'ABL-agree'), ('+ round 2, no agreement', 'ABL-r2-noagree'),
             ('SBD+ (agreement + round 2), k=20', 'SBD+'), ('SBD+ + round 3', 'ABL-r3'),
             ('SBD+ k=5', 'ABL-k5'), ('SBD+ k=10', 'ABL-k10'), ('SBD+ k=40', 'ABL-k40')]
    PM = {lab: probs(d, m, gs) for lab, m in order}
    t, _ = table_from(y, PM, X_LABELS, ['SBD (Bank-0)', 'SBD+ (agreement + round 2), k=20'], B=300)
    t.to_csv(f'{OUT3}/P3_ablation.csv', index=False); print('===== Ablation (n=%d)' % len(y)); display(t)
# ---- Part D tables (definitions on FR-NFR, Sec)
DEFRES = {}
if RUN_D:
    T = TASKS['FR-NFR']; zf = f'{WORK}/FR-NFR_ZS.jsonl'
    DEFRES['FR-NFR'] = evaluate('FR-NFR', T['labels'], T['df'],
        lambda s: [zf, f'{WORK}/FR-NFR_A_seed{s}.jsonl', f'{P3}/FR-NFR_A_seed{s}.jsonl'],
        lambda f: [zf, f'{WORK}/FR-NFR_B_fold{f}.jsonl', f'{P3}/FR-NFR_B_fold{f}.jsonl'],
        ['ZS', 'RAND5', 'SIM5', 'SIM-BAL-TFIDF', 'DEF-ZS', 'DEF-SIM5'], {}, ['ZS', 'RAND5'],
        reported={'ZS': 0.67, 'RAND5': 0.61})
    if 'Sec' in TASKS:
        T = TASKS['Sec']; zf = f'{WORK}/phase2/Sec_ZS.jsonl'
        DEFRES['Sec'] = evaluate('Sec', T['labels'], T['df'],
            lambda s: [zf, f'{WORK}/phase2/Sec_A_seed{s}.jsonl', f'{P3}/Sec_A_seed{s}.jsonl'],
            lambda f: [zf, f'{WORK}/phase2/Sec_B_fold{f}.jsonl', f'{P3}/Sec_B_fold{f}.jsonl'],
            ['ZS', 'RAND5', 'SIM5', 'SIM-BAL-TFIDF', 'DEF-ZS', 'DEF-SIM5'], {}, ['ZS', 'RAND5'],
            reported={'ZS': 0.58, 'RAND5': 0.48})
    for task, (tA, tB, pc, _) in DEFRES.items():
        tA.to_csv(f'{OUT3}/P3_{task}_defs_A.csv', index=False); tB.to_csv(f'{OUT3}/P3_{task}_defs_B.csv', index=False)
        print(f'===== {task} (definitions) A'); display(tA); print(f'===== {task} (definitions) B'); display(tB)
# ---- Part E table
rows = [{'dataset': k, 'n': len(y), 'emb_zs_macro_f1': round(mf1(y, p, l), 4), 'emb_zs_accuracy': round(accuracy_score(y, p), 4)}
        for k, (y, p, l) in EMB.items()]
pd.DataFrame(rows).to_csv(f'{OUT3}/P3_embedding_zero_shot.csv', index=False); display(pd.DataFrame(rows))
""")
code(r"""
with open(f'{OUT3}/run_info_phase3.json', 'w') as f:
    json.dump({'model': USED_MODEL, 'embedding': EMB_ID, 'abl_n': ABL_N, 'domains': {n: {'pool': len(D['pool']), 'test': int(D['test'].sum()), 'k': D['k']}
               for n, D in DOMAINS.items()}, 'defs': DEFS, 'data_commit': 'quality-attributes/datasets@e9cb230'}, f, indent=1)
zpath = '/content/phase3_results.zip'
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for fn in glob.glob(f'{OUT3}/*'): z.write(fn, 'results/' + os.path.basename(fn))
    for fn in glob.glob(f'{P3}/*.jsonl'): z.write(fn, 'predictions/' + os.path.basename(fn))
print("Zip ready:", zpath, round(os.path.getsize(zpath) / 1e6, 1), "MB")
""")
code("from google.colab import files\nfiles.download('/content/phase3_results.zip')", 'colab')
md("## ✅ Ho gaya! `phase3_results.zip` Claude ko bhej dein. (Drive ke `topic1_llama/phase3` mein bhi sab save hai.)")

nb = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
      'metadata': {'accelerator': 'GPU', 'colab': {'provenance': []},
                   'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}}
json.dump(nb, open(sys.argv[1], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('written', len(cells), 'cells')
