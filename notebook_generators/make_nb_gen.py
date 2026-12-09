import json, sys

main = json.load(open('/home/claude/datasets/Notebook_Topic1_Llama_Experiments.ipynb'))
S = lambda i: ''.join(main['cells'][i]['source'])

cells = []
def _src(s):
    L = s.strip('\n').split('\n'); return [l + '\n' for l in L[:-1]] + [L[-1]]
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': _src(s)})
def code(s): cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': _src(s)})

md(r"""
# Reproduction check: base paper jaisa "generation" scoring
**Kyun:** MC-NFR par base paper ne Llama ka zero-shot 0.68 aur RAND5 0.80 report kiya, hamara 0.50 / 0.55 aaya.
Base paper model se **text likhwata** tha (temperature 0) aur label parse karta tha. Hum ne **label probability** use ki.
Ye notebook wahi splits, wahi prompts, wahi examples ke saath **generation** se chalata hai, taake pata chale ke farq scoring ki wajah se hai ya nahi.

**Purane results ko ye notebook nahi chhedta** (alag folder: `topic1_llama/gencheck`).

**Waqt:** ~20–30 min (T4). **Runtime → T4 GPU → Run all.** Aakhir mein `gencheck_results.zip` download hogi → Claude ko bhej dein.
""")
md("## 0. Setup"); code(S(2))
md("## 1. Settings")
code(S(4) + r"""

GEN = f'{WORK}/gencheck'; os.makedirs(GEN, exist_ok=True)
GEN_METHODS = ['RAND1', 'RAND3', 'RAND5', 'SIM5']      # + ZS
""")
md("## 2. Data"); code(S(6))
md("## 3. Prompt (base paper Table 1)"); code(S(8))
md("## 4. Model"); code(S(10)); code(S(11))
md("## 5. Examples (bilkul main notebook jaise)"); code(S(13))
md(r"""
## 6. Generation runner
Greedy decoding (= temperature 0), max 12 naye tokens. Output mein jo label sab se pehle mile wahi prediction.
Koi label na mile to **INVALID** (galat gina jayega), aur hum invalid rate bhi report karte hain.
""")
code(r"""
def parse(out, labels):
    o = out.lower(); best, pos = 'INVALID', 10**9
    for l in sorted(labels, key=len, reverse=True):
        k = o.find(l.lower())
        if 0 <= k < pos: best, pos = l, k
    return best

def _done(path):
    d = {}
    if os.path.exists(path):
        for line in open(path):
            try: r = json.loads(line); d[(r['m'], r['g'])] = r
            except Exception: pass
    return d

@torch.no_grad()
def gen_jobs(path, jobs, labels, tag):
    global BATCH
    done = _done(path); todo = [j for j in jobs if (j[0], j[1]) not in done]
    if not todo: return done
    todo.sort(key=lambda j: len(j[2])); print(f"{tag}: {len(done)} saved, {len(todo)} baaki"); t0 = time.time(); k = 0
    with open(path, 'a') as f:
        while k < len(todo):
            ch = todo[k:k + BATCH]
            try:
                enc = tok([chat(j[2]) for j in ch], return_tensors='pt', padding=True, add_special_tokens=False).to(llm.device)
                out = llm.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); BATCH = max(1, BATCH // 2); print("OOM -> BATCH =", BATCH); continue
            txt = tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
            for (m, g, _), t in zip(ch, txt):
                r = {'m': m, 'g': int(g), 'out': t.strip(), 'pred': parse(t, labels)}
                f.write(json.dumps(r) + '\n'); done[(m, int(g))] = r
            f.flush(); k += len(ch)
            if (k // BATCH) % 25 == 0 or k == len(todo):
                el = time.time() - t0; print(f"   {k}/{len(todo)} | {el/60:.1f} min | baqi ~{el/k*(len(todo)-k)/60:.0f} min")
    return done
""")
md("## 7. Run ⏳ (Part A: 5 seeds, base paper protocol; Part B: MC-NFR 10-fold)")
code(r"""
from sklearn.model_selection import train_test_split, StratifiedKFold
def holdout_split(df, seed):
    idx, y = np.arange(len(df)), df['label'].values
    trval, te = train_test_split(idx, test_size=0.1, stratify=y, random_state=seed)
    tr, va = train_test_split(trval, test_size=1 / 9, stratify=y[trval], random_state=seed)
    return tr, te

RUNS = []   # (task, part, sid, gs, path)
for task, T in TASKS.items():
    df, labels = T['df'], T['labels']
    for s in SEEDS:
        tr, te = holdout_split(df, s); ctx = Ctx(df.iloc[tr], df.iloc[te], labels, T['per_class'], s)
        jobs = [(m, g, build_prompt(ctx.test.at[g, 'text'], labels, ctx.examples(m, g)))
                for m in ['ZS'] + GEN_METHODS for g in ctx.test.index]
        p = f'{GEN}/{task}_A_seed{s}.jsonl'; gen_jobs(p, jobs, labels, f'{task} A seed{s}')
        RUNS.append((task, 'A', s, df.index[te], p))
T = TASKS['MC-NFR']; df, labels = T['df'], T['labels']
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=0)
for fold, (tr, te) in enumerate(skf.split(df, df['label'])):
    ctx = Ctx(df.iloc[tr], df.iloc[te], labels, T['per_class'], 1000 + fold)
    jobs = [(m, g, build_prompt(ctx.test.at[g, 'text'], labels, ctx.examples(m, g)))
            for m in ['ZS', 'RAND5', 'SIM5'] for g in ctx.test.index]
    p = f'{GEN}/MC-NFR_B_fold{fold}.jsonl'; gen_jobs(p, jobs, labels, f'MC-NFR B fold{fold}')
    RUNS.append(('MC-NFR', 'B', fold, df.index[te], p))
print("✅ Generation complete")
""")
md("## 8. Results")
code(r"""
from sklearn.metrics import f1_score
REPORTED = {'FR-NFR': {'ZS': 0.67, 'RAND1': 0.40, 'RAND3': 0.53, 'RAND5': 0.61},
            'MC-NFR': {'ZS': 0.68, 'RAND1': 0.75, 'RAND3': 0.76, 'RAND5': 0.80}}
rows, cv = [], {}
for task in TASKS:
    labels = TASKS[task]['labels']; df = TASKS[task]['df']
    for m in ['ZS'] + GEN_METHODS:
        f1s, f1v, inv, f1s_valid = [], [], [], []
        for (t, part, sid, gs, p) in RUNS:
            if t != task or part != 'A': continue
            d = _done(p); y = df.loc[gs, 'label'].values; pr = np.array([d[(m, int(g))]['pred'] for g in gs])
            f1s.append(f1_score(y, pr, labels=labels, average='macro', zero_division=0)); inv.append((pr == 'INVALID').mean())
            ok = pr != 'INVALID'
            f1s_valid.append(f1_score(y[ok], pr[ok], labels=labels, average='macro', zero_division=0) if ok.any() else np.nan)
        rows.append({'task': task, 'protocol': 'A (5 seeds)', 'method': m, 'gen_macro_f1': f'{np.mean(f1s):.3f} ± {np.std(f1s):.3f}',
                     'gen_macro_f1_valid_only': round(np.nanmean(f1s_valid), 3), 'invalid_rate': round(np.mean(inv), 3),
                     'seed_min': round(min(f1s), 3), 'seed_max': round(max(f1s), 3), 'base_paper': REPORTED[task].get(m, '')})
labels = TASKS['MC-NFR']['labels']; df = TASKS['MC-NFR']['df']
for m in ['ZS', 'RAND5', 'SIM5']:
    ys, ps = [], []
    for (t, part, sid, gs, p) in RUNS:
        if t == 'MC-NFR' and part == 'B':
            d = _done(p); ys += list(df.loc[gs, 'label']); ps += [d[(m, int(g))]['pred'] for g in gs]
    ys, ps = np.array(ys), np.array(ps)
    rows.append({'task': 'MC-NFR', 'protocol': 'B (10-fold, n=369)', 'method': m,
                 'gen_macro_f1': f"{f1_score(ys, ps, labels=labels, average='macro', zero_division=0):.3f}",
                 'gen_macro_f1_valid_only': round(f1_score(ys[ps != 'INVALID'], ps[ps != 'INVALID'], labels=labels, average='macro', zero_division=0), 3),
                 'invalid_rate': round((ps == 'INVALID').mean(), 3), 'base_paper': REPORTED['MC-NFR'].get(m, '')})
res = pd.DataFrame(rows); res.to_csv(f'{GEN}/gencheck_summary.csv', index=False); display(res)

# kuch sample outputs (parsing check)
d = _done(f'{GEN}/MC-NFR_A_seed0.jsonl')
pd.DataFrame(list(d.values())[:25])[['m', 'out', 'pred']].to_csv(f'{GEN}/sample_outputs.csv', index=False)
display(pd.DataFrame(list(d.values())[:25])[['m', 'out', 'pred']])
""")
code(r"""
zpath = '/content/gencheck_results.zip'
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for fn in glob.glob(f'{GEN}/*'): z.write(fn, 'gencheck/' + os.path.basename(fn))
from google.colab import files
files.download(zpath)
""")
md("## ✅ Ho gaya! `gencheck_results.zip` Claude ko bhej dein.")

nb = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
      'metadata': {'accelerator': 'GPU', 'colab': {'provenance': []},
                   'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}}
json.dump(nb, open(sys.argv[1], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('written', len(cells), 'cells')
