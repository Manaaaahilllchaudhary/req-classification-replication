import json, sys

P3NB = json.load(open('/home/claude/datasets/Notebook_Topic1_Phase3.ipynb'))
P2NB = json.load(open('/home/claude/datasets/Notebook_Topic1_Phase2.ipynb'))
P4NB = json.load(open('/home/claude/datasets/Notebook_Topic1_Phase4.ipynb'))
S3 = lambda i: ''.join(P3NB['cells'][i]['source'])
S2 = lambda i: ''.join(P2NB['cells'][i]['source'])
S4 = lambda i: ''.join(P4NB['cells'][i]['source'])
LOADER = [S4(i) for i in range(len(P4NB['cells'])) if 'BitsAndBytesConfig' in S4(i)][0]

cells = []
def _src(s):
    L = s.strip('\n').split('\n'); return [l + '\n' for l in L[:-1]] + [L[-1]]
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': _src(s)})
def code(s, tag=None):
    cells.append({'cell_type': 'code', 'metadata': ({'tags': [tag]} if tag else {}),
                  'execution_count': None, 'outputs': [], 'source': _src(s)})

md(r"""
# Topic 1: Phase 5 (Novelty): Source-anchored SBD+ aur Auto-generated definitions
Teeno models par (Llama-3.2-3B main, Qwen2.5-7B aur Mistral-7B generalization). Purani files ko ye notebook **nahi chhedta**; sab `topic1_llama/phase5/<model>` mein save hota hai.

| Idea | Kya | Pehle se tay success criteria |
|---|---|---|
| **1. Source-anchored SBD+ (SA-SBD+)** | Bank = PROMISE ke labeled examples **+** naye domain ke self-labeled examples. Har class ka sab se milta-julta example **dono mein se** chuna jata hai, aur pool ko pehle PROMISE examples ke saath label kiya jata hai | Har model par StackOverflow **aur** PURE dono par `max(PROMISE examples, SBD+) − 0.01` se kam na ho, aur zero-shot se significant behtar |
| **1b. UNION-SBD+** | Sasta version: purana SBD+ bank + PROMISE examples, bas retrieval union se | Same |
| **2. Auto-definitions** | Definitions model khud likhe: (a) sirf class ke naam se (ADEF-N), (b) 5 training examples dekh kar (ADEF-E) | Haath se likhi definitions se 0.02 se zyada kam na hon, aur zyada tar model×task par zero-shot se significant behtar |

**Waqt:** Llama ~1 ghanta; Qwen aur Mistral ~2–3 ghante har ek (4-bit). Alag accounts par alag model chala sakti hain:
Settings mein `RUN_MODELS` badlein. Agar is account mein us model ki purani files (Phase 1–4) nahi hain, notebook zaroori baseline khud chala lega (thora zyada waqt).

**Runtime → T4 GPU → Run all.** Aakhir mein `phase5_results.zip` → **Claude ko bhej dein.**
""")
md("## 0. Setup")
code(S3(2).replace('!pip -q install sentence-transformers', '!pip -q install sentence-transformers bitsandbytes'), 'colab')
md("## 1. Settings")
code(S3(4) + r"""

P5 = f'{WORK}/phase5'; OUT5 = f'{P5}/results'; os.makedirs(OUT5, exist_ok=True)
MODELS = {'Llama-3.2-3B': ('unsloth/Llama-3.2-3B-Instruct', False),     # (model id, 4-bit?)  main model, fp16 jaise pehle
          'Qwen2.5-7B':   ('Qwen/Qwen2.5-7B-Instruct', True),
          'Mistral-7B':   ('unsloth/mistral-7b-instruct-v0.3', True)}
RUN_MODELS = ['Llama-3.2-3B', 'Qwen2.5-7B', 'Mistral-7B']     # is account par jo chalane hain
BATCH = 8
""")
md("## 2. Data"); code(S3(6)); code(S3(7)); code(S3(8))
md("## 3. Prompts"); code(S3(10)); code(S3(11)); code(S3(12))
code(r"""
def build_prompt_defs(text, labels, examples, defs):
    d = task_desc(labels) + "\nClass definitions:\n" + "\n".join(f"- {l}: {defs[l]}" for l in labels)
    if not examples:
        return f"{d}\n\nRequirement: {text}\nClass →"
    ex = "\n".join(f"Requirement {j + 1}: {t}\nClass → {l}" for j, (t, l) in enumerate(examples))
    return f"{d}\nHere are some examples:\n{ex}\n\nNow classify: {text}\nClass →"

DEF_NAME_PROMPT = ('In software requirements engineering, write a one-sentence definition of the requirement category "{l}". '
                   'Return only the definition.')
DEF_EX_PROMPT = ('Here are example software requirements that belong to the category "{l}":\n{ex}\n\n'
                 'Write a one-sentence definition of the category "{l}" that would help someone classify new requirements '
                 'into this category. Return only the definition.')
def clean_def(o, l):
    o = o.strip().split('\n')[0].strip().strip('"').strip()
    o = re.sub(r'^(definition|' + re.escape(l) + r')\s*[:\-–]\s*', '', o, flags=re.I).strip()
    w = o.split()
    return ' '.join(w[:45]) if len(w) >= 3 else f'requirements about {l.lower()}'
""")
md("## 4. Embeddings + model loader (fp16 ya 4-bit)"); code(S3(15), 'gpu')
code(LOADER.replace(
    "def load_model(mid):\n    global tok, llm, USED_MODEL, _LBL\n    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)\n    tok = AutoTokenizer.from_pretrained(mid)\n    llm = AutoModelForCausalLM.from_pretrained(mid, quantization_config=q, device_map='cuda', dtype=torch.float16)",
    "def load_model(mid, four_bit=True):\n    global tok, llm, USED_MODEL, _LBL\n    tok = AutoTokenizer.from_pretrained(mid)\n    if four_bit:\n        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)\n        llm = AutoModelForCausalLM.from_pretrained(mid, quantization_config=q, device_map='cuda', dtype=torch.float16)\n    else:\n        llm = AutoModelForCausalLM.from_pretrained(mid, device_map='cuda', dtype=torch.float16)") + "\n\n" + S2(14), 'gpu')
md("## 5. Example selection + runner"); code(S3(17)); code(S3(18)); code(S3(19)); code(S3(20)); code(S2(20))

md("## 6. Purani files dhoondhna (na milein to dobara chal jayengi)")
code(r"""
_, _sub = train_test_split(np.arange(len(x_test)), test_size=ABL_N, stratify=x_test['label'], random_state=7)
XS = x_test.iloc[np.sort(_sub)]
CASES = {'NFR-SO': dict(pool=x_pool[['text', 'label']].reset_index(drop=True), test=XS, labels=X_LABELS, src=x_src, k=BANK_PER_CLASS),
         'PURE':   dict(pool=DOMAINS['PURE']['pool'].reset_index(drop=True), labels=D_LABELS, src=d_src, k=10),
         'Issues': dict(pool=DOMAINS['Issues']['pool'].reset_index(drop=True), labels=D_LABELS, src=d_src, k=10)}
for n in ('PURE', 'Issues'):
    CASES[n]['test'] = CASES[n]['pool'][DOMAINS[n]['test']]

def prior(model, ds):
    # (path, method-name) of earlier runs: pool ZS / ZSrev / round2, test ZS / SRC / SBD+ / DEF-ZS
    if model == 'Llama-3.2-3B':
        if ds == 'NFR-SO':
            return dict(zs=(f'{WORK}/X_pool_ZS.jsonl', 'ZS'), rev=(f'{WORK}/phase2/X_pool_ZSrev.jsonl', 'ZSrev'),
                        r2=(f'{WORK}/phase2/X_pool_round2.jsonl', 'BANKLABEL'), tZS=(f'{WORK}/X_test_ZS.jsonl', 'ZS'),
                        tSRC=(f'{WORK}/X_test_SRC.jsonl', 'SRC-SIM-BAL'), tSBDp=(f'{WORK}/phase2/X2_test.jsonl', 'SBD+'),
                        tDEF=(f'{WORK}/phase3/X_test_DEFZS.jsonl', 'DEF-ZS'))
        t = f'{WORK}/phase3/{ds}'
    else:
        t = f'{WORK}/phase4/{model}/' + ('NFRSO' if ds == 'NFR-SO' else ds)
    d = dict(zs=(f'{t}_pool_ZS.jsonl', 'ZS'), rev=(f'{t}_pool_ZSrev.jsonl', 'ZSrev'), r2=(f'{t}_pool_round2.jsonl', 'R2'))
    if model == 'Llama-3.2-3B' or ds != 'NFR-SO':
        d.update(tZS=(f'{t}_pool_ZS.jsonl', 'ZS'), tSRC=(f'{t}_test_SRC.jsonl', 'SRC-SIM-BAL'), tSBDp=(f'{t}_test_SBDplus.jsonl', 'SBD+'),
                 tDEF=(f'{t}_test_DEFZS.jsonl', 'DEF-ZS'))
    else:
        q = f'{WORK}/phase4/{model}/XS'
        d.update(tZS=(f'{q}_ZS.jsonl', 'ZS'), tSRC=(f'{q}_SRC.jsonl', 'SRC-SIM-BAL'), tSBDp=(f'{q}_SBDplus.jsonl', 'SBD+'), tDEF=(f'{q}_DEFZS.jsonl', 'DEF-ZS'))
    return d

def have(path, m, idx):
    d = _load_done(path); return all((m, int(g), 'p') in d for g in idx)

def ensure(path, m, idx, jobs_fn, labels, tag, fallback):
    # purani file mein saare items hain to wahi; warna Phase 5 folder mein chala do
    if have(path, m, idx): return path
    run_jobs(fallback, jobs_fn(), labels, tag + ' (baseline dobara)'); return fallback
""")

md("## 7. Run ⏳")
code(r"""
def pool_state(model, ds, D, out):
    C = CASES[ds]; P = C['pool']; labels = C['labels']; k = C['k']; pr = prior(model, ds)
    zs = ensure(*pr['zs'], P.index, lambda: [(pr['zs'][1], g, 'p', build_prompt(P.at[g, 'text'], labels, [])) for g in P.index], labels, f'{model} {ds} pool ZS', f'{D}/{ds}_pool_ZS.jsonl')
    REV = labels[::-1]
    rv = ensure(*pr['rev'], P.index, lambda: [(pr['rev'][1], g, 'p', build_prompt(P.at[g, 'text'], REV, [])) for g in P.index], REV, f'{model} {ds} pool ZSrev', f'{D}/{ds}_pool_ZSrev.jsonl')
    d1, d2 = _load_done(zs), _load_done(rv)
    P = P.copy()
    A1 = np.array([d1[(pr['zs'][1], g, 'p')]['p'] for g in P.index]); A2 = np.array([d2[(pr['rev'][1], g, 'p')]['p'] for g in P.index])[:, ::-1]
    P['l1'] = [labels[i] for i in A1.argmax(1)]; P['l2'] = [labels[i] for i in A2.argmax(1)]
    P['c1'] = A1.max(1); P['c12'] = (A1.max(1) + A2[np.arange(len(A2)), A1.argmax(1)]) / 2; P['agree'] = P['l1'] == P['l2']
    bank1 = make_bank(P, 'l1', 'c12', P['agree'], labels, k)
    ctx = Ctx2(as_pool(bank1, 'l1'), P, labels, 1, 0, exclude_same=True)
    r2 = ensure(*pr['r2'], P.index, lambda: named_jobs(ctx, [(pr['r2'][1], 'SBD+')]), labels, f'{model} {ds} pool round2', f'{D}/{ds}_pool_round2.jsonl')
    d3 = _load_done(r2); A3 = np.array([d3[(pr['r2'][1], g, 'p')]['p'] for g in P.index])
    P['l3'] = [labels[i] for i in A3.argmax(1)]; P['c3'] = A3.max(1)
    bank2 = make_bank(P, 'l3', 'c3', (P['l3'] == P['l1']) & P['agree'], labels, k)
    return P, bank1, bank2, A1

def union_pool(src, bank, col):
    return pd.concat([src[['text', 'label']].assign(origin='PROMISE'), as_pool(bank, col).assign(origin='target')]).reset_index(drop=True)

def run_idea1(model, D):
    pur = []
    for ds, C in CASES.items():
        labels, src, test, k = C['labels'], C['src'], C['test'], C['k']; pr = prior(model, ds)
        P, bank1, bank2, A1 = pool_state(model, ds, D, D)
        # baselines on test (purani files ya dobara)
        ensure(*pr['tZS'], test.index, lambda: [(pr['tZS'][1], g, 'p', build_prompt(test.at[g, 'text'], labels, [])) for g in test.index], labels, f'{model} {ds} test ZS', f'{D}/{ds}_test_ZS.jsonl')
        ensure(*pr['tSRC'], test.index, lambda: named_jobs(Ctx2(src, test, labels, 1, 0), [('SRC-SIM-BAL', 'SBD+')]), labels, f'{model} {ds} test SRC', f'{D}/{ds}_test_SRC.jsonl')
        ex_self = ds != 'NFR-SO'
        ensure(*pr['tSBDp'], test.index, lambda: named_jobs(Ctx2(as_pool(bank2, 'l3'), test, labels, 1, 0, exclude_same=ex_self), [('SBD+', 'SBD+')]), labels, f'{model} {ds} test SBD+', f'{D}/{ds}_test_SBDplus.jsonl')
        # 1b) UNION-SBD+
        U = union_pool(src, bank2, 'l3')
        run_jobs(f'{D}/{ds}_test_UNION.jsonl', named_jobs(Ctx2(U, test, labels, 1, 0, exclude_same=ex_self), [('UNION-SBD+', 'SBD+')]), labels, f'{model} {ds} UNION-SBD+')
        # 1) SA-SBD+: pool ko PROMISE examples ke saath label karo
        dS = run_jobs(f'{D}/{ds}_pool_SRC.jsonl', named_jobs(Ctx2(src, P, labels, 1, 0), [('PSRC', 'SBD+')]), labels, f'{model} {ds} pool SRC-label')
        AS = np.array([dS[('PSRC', g, 'p')]['p'] for g in P.index])
        P['lS'] = [labels[i] for i in AS.argmax(1)]; P['cS'] = (AS.max(1) + A1[np.arange(len(A1)), AS.argmax(1)]) / 2
        okS = P['lS'] == P['l1']
        bankS1 = make_bank(P, 'lS', 'cS', okS, labels, k)
        dS2 = run_jobs(f'{D}/{ds}_pool_SAr2.jsonl', named_jobs(Ctx2(union_pool(src, bankS1, 'lS'), P, labels, 1, 0, exclude_same=True), [('SAR2', 'SBD+')]),
                       labels, f'{model} {ds} pool SA round2')
        AS2 = np.array([dS2[('SAR2', g, 'p')]['p'] for g in P.index])
        P['lS2'] = [labels[i] for i in AS2.argmax(1)]; P['cS2'] = AS2.max(1)
        bankS2 = make_bank(P, 'lS2', 'cS2', (P['lS2'] == P['lS']) & okS, labels, k)
        run_jobs(f'{D}/{ds}_test_SA.jsonl', named_jobs(Ctx2(union_pool(src, bankS2, 'lS2'), test, labels, 1, 0, exclude_same=ex_self), [('SA-SBD+', 'SBD+')]),
                 labels, f'{model} {ds} SA-SBD+')
        pur += purity_rows(ds, {'Bank-2 (SBD+)': (bank2, 'l3'), 'SA bank (target part)': (bankS2, 'lS2')}, labels)
        bank2.to_csv(f'{D}/{ds}_bank2.csv', index=False); bankS2.to_csv(f'{D}/{ds}_bankSA.csv', index=False)
    pd.DataFrame(pur).assign(model=MODELS_SHORT).to_csv(f'{D}/bank_purity.csv', index=False)

def make_defs(model, D):
    # ADEF-N: sirf naam se (ek dafa). ADEF-E: 5 training examples se (har fold ke liye alag; cross ke liye PROMISE se)
    all_labels = sorted(set(TASKS['FR-NFR']['labels'] + MC_LABELS + ['Security', 'Non-security'] + X_LABELS + D_LABELS))
    gN = gen_run(f'{D}/defs_name.jsonl', [(l, DEF_NAME_PROMPT.format(l=l)) for l in all_labels], 60, True, f'{model} ADEF-N')
    defsN = {l: clean_def(gN[l], l) for l in all_labels}
    items = []
    def ex_items(key, df, labels, seed):
        for l in labels:
            pool = df[df['label'] == l]
            if len(pool) == 0: continue
            ex = '\n'.join(f'- {t}' for t in pool.sample(n=min(5, len(pool)), random_state=seed)['text'])
            items.append((f'{key}|{l}', DEF_EX_PROMPT.format(l=l, ex=ex)))
    for task in ['FR-NFR', 'MC-NFR', 'Sec']:
        T = TASKS[task]
        for f, (tr, te) in enumerate(cv_splits(T['df'])): ex_items(f'{task}|{f}', T['df'].iloc[tr], T['labels'], 1000 + f)
    ex_items('X', x_src, X_LABELS, 0); ex_items('D', d_src, D_LABELS, 0)
    gE = gen_run(f'{D}/defs_examples.jsonl', items, 60, True, f'{model} ADEF-E')
    defsE = {k: clean_def(v, k.split('|')[-1]) for k, v in gE.items()}
    json.dump({'name': defsN, 'examples': defsE}, open(f'{D}/definitions.json', 'w'), indent=1)
    return defsN, defsE

def get_defsE(defsE, key, labels, defsN):
    return {l: defsE.get(f'{key}|{l}', defsN[l]) for l in labels}

def run_idea2(model, D):
    defsN, defsE = make_defs(model, D)
    for task in ['FR-NFR', 'MC-NFR', 'Sec']:
        T = TASKS[task]; df, labels = T['df'], T['labels']
        for f, (tr, te) in enumerate(cv_splits(df)):
            gs = df.index[te]; dE = get_defsE(defsE, f'{task}|{f}', labels, defsN)
            jobs = [('ADEF-N', g, 'p', build_prompt_defs(df.at[g, 'text'], labels, [], defsN)) for g in gs] + \
                   [('ADEF-E', g, 'p', build_prompt_defs(df.at[g, 'text'], labels, [], dE)) for g in gs]
            run_jobs(f'{D}/{task}_B_fold{f}_adef.jsonl', jobs, labels, f'{model} {task} fold{f} ADEF')
    for ds, C in CASES.items():
        labels, test = C['labels'], C['test']; dE = get_defsE(defsE, 'X' if ds == 'NFR-SO' else 'D', labels, defsN)
        jobs = [('ADEF-N', g, 'p', build_prompt_defs(test.at[g, 'text'], labels, [], defsN)) for g in test.index] + \
               [('ADEF-E', g, 'p', build_prompt_defs(test.at[g, 'text'], labels, [], dE)) for g in test.index]
        run_jobs(f'{D}/{ds}_test_adef.jsonl', jobs, labels, f'{model} {ds} ADEF')
        pr = prior(model, ds)    # manual DEF-ZS baseline
        ensure(*pr['tDEF'], test.index, lambda: [('DEF-ZS', g, 'p', build_prompt_def(test.at[g, 'text'], labels, [])) for g in test.index], labels, f'{model} {ds} DEF-ZS', f'{D}/{ds}_test_DEFZS.jsonl')

for short in RUN_MODELS:
    D = f'{P5}/{short}'; os.makedirs(D, exist_ok=True); MODELS_SHORT = short
    if os.path.exists(f'{D}/_DONE'): print(short, 'pehle hi complete, skip'); continue
    t0 = time.time(); mid, q4 = MODELS[short]; print(f'========== {short}: loading {mid} ({"4-bit" if q4 else "fp16"})')
    load_model(mid, q4)
    run_idea2(short, D)          # chhota hissa pehle
    run_idea1(short, D)
    open(f'{D}/_DONE', 'w').write(mid); print(f'✅ {short} complete in {(time.time() - t0) / 60:.0f} min'); unload_model()
""", 'gpu')

md("## 8. Results (sirf Phase 5 ke comparisons; Claude baaki sab khud jod legi)")
code(S3(32))
code(r"""
def first_existing(cands, m, idx):
    for p in cands:
        if os.path.exists(p) and have(p, m, idx): return _load_done(p)
    return None

rows, comps, share = [], [], []
for short in [m for m in MODELS if os.path.exists(f'{P5}/{m}/_DONE')]:
    D = f'{P5}/{short}'
    # ---- Idea 1
    for ds, C in CASES.items():
        labels, test = C['labels'], C['test']; y = test['label'].values; idx = test.index; pr = prior(short, ds); P = {}
        for key, fb, m in [('tZS', 'test_ZS', 'ZS'), ('tSRC', 'test_SRC', 'SRC-SIM-BAL'), ('tSBDp', 'test_SBDplus', 'SBD+'), ('tDEF', 'test_DEFZS', 'DEF-ZS')]:
            d = first_existing([pr[key][0], f'{D}/{ds}_{fb}.jsonl'], m, idx)
            if d is not None: P[m] = to_lab(probs(d, m, idx), labels)
        for fn, m in [('test_UNION', 'UNION-SBD+'), ('test_SA', 'SA-SBD+')]:
            P[m] = to_lab(probs(_load_done(f'{D}/{ds}_{fn}.jsonl'), m, idx), labels)
        da = _load_done(f'{D}/{ds}_test_adef.jsonl')
        for m in ('ADEF-N', 'ADEF-E'): P[m] = to_lab(probs(da, m, idx), labels)
        for m, p in P.items():
            rows.append({'model': short, 'dataset': ds, 'method': m, 'n': len(y), 'macro_f1': round(mf1(y, p, labels), 4),
                         'accuracy': round(accuracy_score(y, p), 4)})
        pairs = [(a, b) for a, b in [('SA-SBD+', 'ZS'), ('SA-SBD+', 'SRC-SIM-BAL'), ('SA-SBD+', 'SBD+'), ('UNION-SBD+', 'ZS'), ('UNION-SBD+', 'SRC-SIM-BAL'),
                                     ('UNION-SBD+', 'SBD+'), ('ADEF-N', 'ZS'), ('ADEF-E', 'ZS'), ('ADEF-N', 'DEF-ZS'), ('ADEF-E', 'DEF-ZS')] if a in P and b in P]
        raw = [mcnemar(y, P[a], P[b]) for a, b in pairs]; adj = holm(raw)
        for (a, b), r, q in zip(pairs, raw, adj):
            comps.append({'model': short, 'dataset': ds, 'comparison': f'{a} vs {b}', 'delta': round(mf1(y, P[a], labels) - mf1(y, P[b], labels), 4), 'p_holm': f'{q:.2e}'})
        # retrieval mein kitne examples PROMISE se aaye
        for nm, bk in [('UNION-SBD+', f'{D}/{ds}_bank2.csv'), ('SA-SBD+', f'{D}/{ds}_bankSA.csv')]:
            b = pd.read_csv(bk); col = 'l3' if nm == 'UNION-SBD+' else 'lS2'
            ctx = Ctx2(union_pool(C['src'], b, col), test, labels, 1, 0, exclude_same=(ds != 'NFR-SO'))
            org = ctx.pool['origin'].values; txt = {t: o for t, o in zip(ctx.pool['text'], org)}
            ex = [e for g in idx for e in ctx.examples('SBD+', g)]
            share.append({'model': short, 'dataset': ds, 'method': nm, 'share_from_PROMISE': round(np.mean([txt.get(t) == 'PROMISE' for t, _ in ex]), 3)})
    # ---- Idea 2 on PROMISE tasks (10-fold)
    for task in ['FR-NFR', 'MC-NFR', 'Sec']:
        T = TASKS[task]; df, labels = T['df'], T['labels']; y, P = [], {m: [] for m in ('ZS', 'DEF-ZS', 'ADEF-N', 'ADEF-E')}; ok = True
        for f, (tr, te) in enumerate(cv_splits(df)):
            gs = df.index[te]; y += list(df.loc[gs, 'label'])
            if short == 'Llama-3.2-3B':
                zf = f'{WORK}/{task}_ZS.jsonl' if task != 'Sec' else f'{WORK}/phase2/Sec_ZS.jsonl'
                dfile = f'{WORK}/phase2/MC-NFR_B_fold{f}.jsonl' if task == 'MC-NFR' else f'{WORK}/phase3/{task}_B_fold{f}.jsonl'
                base = recs(zf, dfile)
            else:
                base = recs(f'{WORK}/phase4/{short}/{task}_B_fold{f}.jsonl')
            da = _load_done(f'{D}/{task}_B_fold{f}_adef.jsonl')
            for m in ('ZS', 'DEF-ZS'):
                if all((m, int(g), 'p') in base for g in gs): P[m] += list(to_lab(probs(base, m, gs), labels))
                else: ok = False
            for m in ('ADEF-N', 'ADEF-E'): P[m] += list(to_lab(probs(da, m, gs), labels))
        y = np.array(y); P = {m: np.array(v) for m, v in P.items() if len(v) == len(y)}
        for m, p in P.items():
            rows.append({'model': short, 'dataset': task, 'method': m, 'n': len(y), 'macro_f1': round(mf1(y, p, labels), 4), 'accuracy': round(accuracy_score(y, p), 4)})
        pairs = [(a, b) for a, b in [('ADEF-N', 'ZS'), ('ADEF-E', 'ZS'), ('ADEF-N', 'DEF-ZS'), ('ADEF-E', 'DEF-ZS')] if a in P and b in P]
        raw = [mcnemar(y, P[a], P[b]) for a, b in pairs]; adj = holm(raw) if raw else []
        for (a, b), r, q in zip(pairs, raw, adj):
            comps.append({'model': short, 'dataset': task, 'comparison': f'{a} vs {b}', 'delta': round(mf1(y, P[a], labels) - mf1(y, P[b], labels), 4), 'p_holm': f'{q:.2e}'})
R = pd.DataFrame(rows); Cp = pd.DataFrame(comps); Sh = pd.DataFrame(share)
R.to_csv(f'{OUT5}/P5_results.csv', index=False); Cp.to_csv(f'{OUT5}/P5_comparisons.csv', index=False); Sh.to_csv(f'{OUT5}/P5_source_share.csv', index=False)
if len(R): display(R.pivot_table(index=['dataset', 'method'], columns='model', values='macro_f1').round(3))
display(Cp); display(Sh)
""")
code(r"""
zpath = '/content/phase5_results.zip'
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for fn in glob.glob(f'{OUT5}/*'): z.write(fn, 'results/' + os.path.basename(fn))
    for fn in glob.glob(f'{P5}/*/*'):
        if fn.endswith(('.jsonl', '.json', '.csv')): z.write(fn, 'predictions/' + fn.split('/')[-2] + '/' + os.path.basename(fn))
print("Zip ready:", zpath, round(os.path.getsize(zpath) / 1e6, 1), "MB")
""")
code("from google.colab import files\nfiles.download('/content/phase5_results.zip')", 'colab')
md("## ✅ Ho gaya! `phase5_results.zip` Claude ko bhej dein. (Jis account par jo model chala, us account ki zip.)")

nb = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
      'metadata': {'accelerator': 'GPU', 'colab': {'provenance': []},
                   'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}}
json.dump(nb, open(sys.argv[1], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('written', len(cells), 'cells')
