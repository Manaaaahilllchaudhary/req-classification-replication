import json, sys

main = json.load(open('/home/claude/datasets/Notebook_Topic1_Llama_Experiments.ipynb'))
S = lambda i: ''.join(main['cells'][i]['source'])

cells = []
def _src(s):
    L = s.strip('\n').split('\n'); return [l + '\n' for l in L[:-1]] + [L[-1]]
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': _src(s)})
def code(s, tag=None):
    cells.append({'cell_type': 'code', 'metadata': ({'tags': [tag]} if tag else {}),
                  'execution_count': None, 'outputs': [], 'source': _src(s)})

md(r"""
# Topic 1: Phase 2 (Novelty + Completeness), Llama-3.2-3B-Instruct
Model **wahi** hai (base paper wala). Phase 1 ke results (`topic1_llama`) ko ye notebook **nahi chhedta**, sab kuch `topic1_llama/phase2` mein save hota hai.

| Part | Kya | Kyun | Waqt (T4) |
|---|---|---|---|
| 1 | **SecReq** (Security vs Non-security), base paper ka teesra task | Teeno tasks cover | ~15–25 min |
| 2 | MC-NFR: **Top-K Class Retrieval (TKC)**, naya method + class-definition prompt | Novelty + prompt sensitivity | ~20–30 min |
| 3 | Cross-dataset: **SBD+** (agreement filter + 2-round bank) | SBD ki kamzor classes theek karna | ~60–80 min |
| 4 | **Contamination check** (paraphrase + memorization probe) | Reviewer ka sawal band | ~15–25 min |
| 5 | Saari tables + statistics → `phase2_results.zip` | | 3 min |

### Shuru karne se pehle (sirf ek dafa)
1. **SecReq download:** https://zenodo.org/records/4530183 se ye **3 files** download karein: `CPN.csv`, `ePurse-selective.csv`, `GPS.csv`.
2. Google Drive mein `research_paper` ke andar naya folder **`SecReq`** banayein aur teeno files us mein daal dein.
3. **Runtime → Change runtime type → T4 GPU → Save**, phir **Runtime → Run all**.

Beech mein ruk jaye → dobara **Run all** (jo ho chuka, skip hoga). Aakhir mein `phase2_results.zip` download hogi → **Claude ko bhej dein.**
""")

md("## 0. Setup")
code(S(2), 'colab')

md("## 1. Settings")
code(S(4) + r"""

P2   = f'{WORK}/phase2'                 # Phase 2 ki saari predictions
OUT2 = f'{P2}/results'
os.makedirs(OUT2, exist_ok=True)
RUN_SEC, RUN_TKC, RUN_SBDPLUS, RUN_CONTAM = True, True, True, True

SEC_METHODS = ['RAND1', 'RAND3', 'RAND5', 'SIM3', 'SIM5', 'SIM-BAL', 'SIM-BAL-TFIDF']
MC_NEW      = ['TKC-EMB3', 'TKC-LLM3', 'TKC-LLM3x2', 'DEF-ZS', 'DEF-RAND5', 'DEF-SIM5']

# Base paper ke online appendix (OSF) ka MC-NFR prompt mile to yahan paste karein (sirf instruction wala hissa,
# "Requirement:" se pehle tak). Khali chhor dein to ye hissa skip ho jayega.
OSF_MC_INSTRUCTION = ''
""")

md("## 2. Data (PROMISE, NFR-SO, SecReq)")
code(S(6))
code(r"""
# ---- SecReq: CPN.csv, ePurse-selective.csv, GPS.csv  (label: sec / nonsec; 'xyz' = unclear, hata dete hain)
def _read_txt(path):
    raw = open(path, 'rb').read()
    for enc in ('utf-8-sig', 'utf-8', 'cp1252', 'latin-1'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass

def _parse_secreq(path):
    rows = []
    for line in _read_txt(path).splitlines():
        m = re.match(r'^\s*"?(.*?)"?\s*[;,\t]\s*"?(sec|nonsec|xyz)"?\s*[;,]*\s*$', line.strip(), flags=re.I)
        if m and len(m.group(1).split()) >= 2:
            rows.append((m.group(1).strip(), m.group(2).lower()))
    return rows

SEC_FILES = [f for f in sorted(glob.glob(f'{BASE}/**/*.csv', recursive=True))
             if re.search(r'(CPN|ePurse|GPS)', os.path.basename(f), re.I) and 'phase2' not in f and 'topic1' not in f]
sec_rows = []
for f in SEC_FILES:
    r = _parse_secreq(f); sec_rows += r
    print(f"{os.path.basename(f)}: {len(r)} lines | sec={sum(x[1]=='sec' for x in r)} nonsec={sum(x[1]=='nonsec' for x in r)} xyz={sum(x[1]=='xyz' for x in r)}")
    if not r:
        print("   ⚠ is file ka format samajh nahi aaya. Pehli 5 lines:"); print('\n'.join(_read_txt(f).splitlines()[:5]))
sec = pd.DataFrame(sec_rows, columns=['text', 'raw'])
sec = sec[sec['raw'].isin(['sec', 'nonsec'])].reset_index(drop=True)
sec['label'] = np.where(sec['raw'] == 'sec', 'Security', 'Non-security')
if len(sec) >= 100:
    TASKS['Sec'] = dict(df=sec[['text', 'label']], labels=['Security', 'Non-security'], per_class=2)
    print("SecReq:", len(sec), sec['label'].value_counts().to_dict(), "(base paper: 510 = 187 sec + 323 nonsec)")
else:
    RUN_SEC = False
    print("⚠ SecReq nahi mila -> Part 1 skip. Drive mein research_paper/SecReq/ mein CPN.csv, ePurse-selective.csv, GPS.csv daalein.")
""")

md("## 3. Prompts (base paper wala + class-definition variant)")
code(S(8))
code(r"""
MC_DEFS = {
    'Availability': 'when and how reliably the system must be available to users (uptime)',
    'Fault tolerance': 'the ability to keep working or recover when failures or errors occur',
    'Legal': 'compliance with laws, regulations, standards, contracts or licences',
    'Look and feel': 'the appearance, style and visual design of the user interface',
    'Maintainability': 'how easily the system can be modified, updated, corrected or extended',
    'Operational': 'the operating environment, platforms and conditions in which the system must run',
    'Performance': 'speed, response time, throughput and capacity of the system',
    'Scalability': 'the ability to handle growth in users, data or workload',
    'Security': 'protection against unauthorised access, and protection of data and privacy',
    'Usability': 'how easy the system is to learn and use for its users',
}

def build_prompt_def(text, labels, examples):
    d = task_desc(labels) + "\nClass definitions:\n" + "\n".join(f"- {l}: {MC_DEFS[l]}" for l in labels)
    if not examples:
        return f"{d}\n\nRequirement: {text}\nClass →"
    ex = "\n".join(f"Requirement {j + 1}: {t}\nClass → {l}" for j, (t, l) in enumerate(examples))
    return f"{d}\nHere are some examples:\n{ex}\n\nNow classify: {text}\nClass →"

def build_prompt_osf(text, labels, examples):
    d = OSF_MC_INSTRUCTION.strip()
    if not examples:
        return f"{d}\n\nRequirement: {text}\nClass →"
    ex = "\n".join(f"Requirement {j + 1}: {t}\nClass → {l}" for j, (t, l) in enumerate(examples))
    return f"{d}\nHere are some examples:\n{ex}\n\nNow classify: {text}\nClass →"

def prompt_for(method, text, labels, examples):
    if method.startswith('DEF-'): return build_prompt_def(text, labels, examples)
    if method.startswith('OSF-'): return build_prompt_osf(text, labels, examples)
    return build_prompt(text, labels, examples)

print(build_prompt_def("The system shall encrypt all passwords.", MC_LABELS, [])[:400], '...')
""")

md("## 4. Model + scoring + generation")
code(S(10), 'gpu')
code(S(11), 'gpu')
code(r"""
@torch.no_grad()
def generate(prompts, max_new_tokens=40, use_chat=True):
    texts = [chat(p) for p in prompts] if use_chat else list(prompts)
    enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=not use_chat).to(llm.device)
    out = llm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
""", 'gpu')

md(r"""
## 5. Example selection (Phase 1 + naye methods)
| Method | Kya |
|---|---|
| **TKC-EMB3** | Embedding se sab se qareeb **3 classes**, har class ka sab se milta-julta 1 example (3 examples) |
| **TKC-LLM3** | Zero-shot LLM ki probability se top **3 classes**, har ek ka sab se milta-julta 1 example |
| **TKC-LLM3x2** | Same, har class ke 2 examples (6) |
| DEF-ZS / DEF-RAND5 / DEF-SIM5 | Prompt mein har class ki 1-line definition (prompt sensitivity check) |
| **SBD+** | SBD ka behtar bank: do prompts ka agreement + doosra round |
""")
code(S(13))
code(r"""
class Ctx2(Ctx):
    def __init__(self, pool, test, labels, per_class, seed, zs=None, exclude_same=False):
        super().__init__(pool, test, labels, per_class, seed)
        self.zs = zs or {}
        if exclude_same:      # bank ka apna item khud ka example na bane
            pt = self.pool['text'].values
            for r, g in enumerate(test.index):
                self.S[r, pt == test.at[g, 'text']] = -9.0

    def _tkc(self, row, classes, m):
        ex = []
        for l in classes:
            idx = np.where(self.pool['label'].values == l)[0]
            for j in idx[np.argsort(-row[idx])][:m]:
                ex.append((row[j], self.pool.at[j, 'text'], l))
        return [(t, l) for _, t, l in sorted(ex, key=lambda x: x[0])]

    def examples(self, method, g):
        for pre in ('DEF-', 'OSF-', 'SBD+-'):
            if method.startswith(pre):
                return self.examples(method[len(pre):], g)
        r = self.pos[g]; row = self.S[r]
        m = re.match(r'^TKC-(EMB|LLM)(\d)(?:x(\d))?$', method)
        if m:
            K, per = int(m.group(2)), int(m.group(3) or 1)
            if m.group(1) == 'EMB':
                sc = {l: row[self.pool['label'].values == l].max() for l in self.labels if (self.pool['label'] == l).any()}
                classes = sorted(sc, key=lambda l: -sc[l])[:K]
            else:
                p = np.array(self.zs[int(g)]); classes = [self.labels[i] for i in np.argsort(-p)[:K]]
            return self._tkc(row, classes, per)
        if method in ('SBD+', 'BANKLABEL'):
            return self._bal(row, 1)
        return super().examples(method, g)

def jobs_for(ctx, methods):
    return [(m, g, 'p', prompt_for(m, ctx.test.at[g, 'text'], ctx.labels, ctx.examples(m, g)))
            for m in methods for g in ctx.test.index]
""")

md("## 6. Runner (Drive mein save + resume + ETA)")
code(S(15))
code(r"""
def gen_run(path, items, max_new_tokens, use_chat, tag):
    # items: list of (key, prompt) -> {key: output}
    global BATCH
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try: d = json.loads(line); done[d['key']] = d['out']
            except Exception: pass
    todo = [it for it in items if it[0] not in done]
    if not todo: return done
    print(f"{tag}: {len(done)} saved, {len(todo)} baaki"); t0, k = time.time(), 0
    todo.sort(key=lambda it: len(it[1]))
    with open(path, 'a') as f:
        while k < len(todo):
            ch = todo[k:k + BATCH]
            try:
                outs = generate([it[1] for it in ch], max_new_tokens, use_chat)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); BATCH = max(1, BATCH // 2); print("OOM -> BATCH =", BATCH); continue
            for (key, _), o in zip(ch, outs):
                f.write(json.dumps({'key': key, 'out': o}) + '\n'); done[key] = o
            f.flush(); k += len(ch)
            if (k // BATCH) % 25 == 0 or k == len(todo):
                el = time.time() - t0; print(f"   {k}/{len(todo)} | {el/60:.1f} min | baqi ~{el/k*(len(todo)-k)/60:.0f} min")
    return done

from sklearn.model_selection import train_test_split, StratifiedKFold
def holdout_split(df, seed):
    idx, y = np.arange(len(df)), df['label'].values
    trval, te = train_test_split(idx, test_size=0.1, stratify=y, random_state=seed)
    tr, va = train_test_split(trval, test_size=1 / 9, stratify=y[trval], random_state=seed)
    return tr, te

def cv_splits(df):
    return list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=0).split(df, df['label']))

def zs_dict(task):
    T = TASKS[task]
    d = run_jobs(f'{WORK}/{task}_ZS.jsonl' if task != 'Sec' else f'{P2}/Sec_ZS.jsonl',
                 zs_jobs(task, T['df'], T['labels']), T['labels'], f'{task} ZS')
    return {g: d[('ZS', g, 'p')]['p'] for g in T['df'].index}
""")

md("## 7. Part 1: SecReq (base paper protocol + 10-fold) ⏳")
code(r"""
if RUN_SEC:
    T = TASKS['Sec']; df, labels = T['df'], T['labels']
    zs_dict('Sec')
    for s in SEEDS:
        tr, te = holdout_split(df, s); ctx = Ctx2(df.iloc[tr], df.iloc[te], labels, T['per_class'], s)
        run_jobs(f'{P2}/Sec_A_seed{s}.jsonl', jobs_for(ctx, SEC_METHODS), labels, f'Sec A seed{s}')
    for fold, (tr, te) in enumerate(cv_splits(df)):
        ctx = Ctx2(df.iloc[tr], df.iloc[te], labels, T['per_class'], 1000 + fold)
        run_jobs(f'{P2}/Sec_B_fold{fold}.jsonl', jobs_for(ctx, SEC_METHODS), labels, f'Sec B fold{fold}')
    print("✅ Part 1 complete")
""", 'gpu')

md("## 8. Part 2: MC-NFR, Top-K Class Retrieval + definition prompt ⏳")
code(r"""
if RUN_TKC:
    T = TASKS['MC-NFR']; df, labels = T['df'], T['labels']
    ZSMC = zs_dict('MC-NFR')
    methods = MC_NEW + (['OSF-ZS', 'OSF-RAND1', 'OSF-RAND3', 'OSF-RAND5'] if OSF_MC_INSTRUCTION.strip() else [])
    for s in SEEDS:
        tr, te = holdout_split(df, s); ctx = Ctx2(df.iloc[tr], df.iloc[te], labels, T['per_class'], s, zs=ZSMC)
        run_jobs(f'{P2}/MC-NFR_A_seed{s}.jsonl', jobs_for(ctx, methods), labels, f'MC-NFR A seed{s}')
    for fold, (tr, te) in enumerate(cv_splits(df)):
        ctx = Ctx2(df.iloc[tr], df.iloc[te], labels, T['per_class'], 1000 + fold, zs=ZSMC)
        run_jobs(f'{P2}/MC-NFR_B_fold{fold}.jsonl', jobs_for(ctx, methods), labels, f'MC-NFR B fold{fold}')
    print("✅ Part 2 complete")
""", 'gpu')

md(r"""
## 9. Part 3: Cross-dataset SBD+ ⏳
1. Phase 1 ka zero-shot pool labeling (3,000) + **ulti class order** wale prompt se dobara labeling → dono agree karein to hi bank ke qabil
2. **Bank-1** = agreed items, har class ke 20 sab se confident
3. **Round 2:** Bank-1 ke examples ke saath pool dobara label (apna item khud ka example nahi banta)
4. **Bank-2** = jahan round 2 aur round 1 dono agree, har class ke 20 sab se confident
5. Test (14,434): **SBD+** (Bank-2, har class ka 1) aur **SBD+-TKC-LLM3** (Bank-2, top-3 classes)
""")
code(r"""
def make_bank(df_, lab_col, conf_col, ok_mask, k=BANK_PER_CLASS):
    out = []
    for l in X_LABELS:
        c = df_[(df_[lab_col] == l) & ok_mask].sort_values(conf_col, ascending=False).head(k)
        if len(c) < 3:     # bohat kam agreement ho to fallback
            c = df_[df_[lab_col] == l].sort_values(conf_col, ascending=False).head(k)
        out.append(c)
    return pd.concat(out).reset_index(drop=True)

if RUN_SBDPLUS:
    pool_df = x_pool.copy(); pool_df.index = range(len(pool_df))
    d1 = run_jobs(f'{WORK}/X_pool_ZS.jsonl',
                  [('ZS', g, 'p', build_prompt(pool_df.at[g, 'text'], X_LABELS, [])) for g in pool_df.index],
                  X_LABELS, 'Pool ZS (Phase 1)')
    REV = X_LABELS[::-1]
    d2 = run_jobs(f'{P2}/X_pool_ZSrev.jsonl',
                  [('ZSrev', g, 'p', build_prompt(pool_df.at[g, 'text'], REV, [])) for g in pool_df.index],
                  REV, 'Pool ZS (reversed class order)')
    P1 = np.array([d1[('ZS', g, 'p')]['p'] for g in pool_df.index])
    P2r = np.array([d2[('ZSrev', g, 'p')]['p'] for g in pool_df.index])[:, ::-1]     # wapas X_LABELS order
    pool_df['l1'] = [X_LABELS[i] for i in P1.argmax(1)]; pool_df['l2'] = [X_LABELS[i] for i in P2r.argmax(1)]
    pool_df['c12'] = (P1.max(1) + P2r[np.arange(len(P2r)), P1.argmax(1)]) / 2
    pool_df['agree'] = pool_df['l1'] == pool_df['l2']
    print("Prompt agreement on pool:", round(pool_df['agree'].mean(), 3))
    bank1 = make_bank(pool_df, 'l1', 'c12', pool_df['agree'])

    ctx_r2 = Ctx2(bank1[['text', 'l1']].rename(columns={'l1': 'label'}), pool_df, X_LABELS, 1, 0, exclude_same=True)
    d3 = run_jobs(f'{P2}/X_pool_round2.jsonl', jobs_for(ctx_r2, ['BANKLABEL']), X_LABELS, 'Pool round 2')
    P3 = np.array([d3[('BANKLABEL', g, 'p')]['p'] for g in pool_df.index])
    pool_df['l3'] = [X_LABELS[i] for i in P3.argmax(1)]; pool_df['c3'] = P3.max(1)
    bank2 = make_bank(pool_df, 'l3', 'c3', (pool_df['l3'] == pool_df['l1']) & pool_df['agree'])

    bank0 = (pool_df.assign(c1=P1.max(1)).sort_values('c1', ascending=False).groupby('l1').head(BANK_PER_CLASS))
    banks = {'Bank-0 (Phase 1 SBD)': (bank0, 'l1'), 'Bank-1 (agreement)': (bank1, 'l1'), 'Bank-2 (SBD+)': (bank2, 'l3')}
    rows = []
    for name, (b, col) in banks.items():
        r = {'bank': name, 'size': len(b), 'purity_all': round(float((b[col] == b['label']).mean()), 3)}
        for l in X_LABELS:
            bl = b[b[col] == l]; r[l] = round(float((bl['label'] == l).mean()), 2) if len(bl) else np.nan
        rows.append(r)
    BANKS = pd.DataFrame(rows); display(BANKS)
    BANKS.to_csv(f'{OUT2}/P2_bank_purity.csv', index=False)
    bank2.to_csv(f'{OUT2}/P2_bank2.csv', index=False)

    dzt = run_jobs(f'{WORK}/X_test_ZS.jsonl',
                   [('ZS', g, 'p', build_prompt(x_test.at[g, 'text'], X_LABELS, [])) for g in x_test.index],
                   X_LABELS, 'Cross test ZS (Phase 1)')
    ZSX = {g: dzt[('ZS', g, 'p')]['p'] for g in x_test.index}
    ctx_t = Ctx2(bank2[['text', 'l3']].rename(columns={'l3': 'label'}), x_test, X_LABELS, 1, 0, zs=ZSX)
    run_jobs(f'{P2}/X2_test.jsonl', jobs_for(ctx_t, ['SBD+', 'SBD+-TKC-LLM3']), X_LABELS, 'Cross test SBD+')
    print("✅ Part 3 complete")
""", 'gpu')

md(r"""
## 10. Part 4: Contamination check ⏳
- **Paraphrase test:** MC-NFR ki 369 requirements model se doosre lafzon mein likhwa kar 10-fold dobara (ZS, SIM5). Agar score bohat na gire → model ne dataset "rata" nahi.
- **Memorization probe:** requirement ka pehla aadha de kar model se baaki likhwaya; asal text se kitna milta hai (ROUGE-L). Paraphrase wale text control hain.
""")
code(r"""
def _lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = dp[j + 1]; dp[j + 1] = prev + 1 if x == y else max(dp[j + 1], dp[j]); prev = cur
    return dp[-1]

def rougeL(ref, hyp):
    r, h = ref.lower().split(), hyp.lower().split()[:len(ref.split())]
    if not r or not h: return 0.0
    l = _lcs(r, h); p, q = l / len(h), l / len(r)
    return 0.0 if l == 0 else 2 * p * q / (p + q)

PARA_PROMPT = ("Rewrite the following software requirement using different words while keeping exactly the same "
               "meaning. Do not add or remove information. Return only the rewritten requirement.\n\nRequirement: {t}")

def clean_para(o, orig):
    o = o.strip().split('\n')[0].strip().strip('"').strip()
    o = re.sub(r'^(rewritten requirement|requirement)\s*:\s*', '', o, flags=re.I).strip()
    return o if len(o.split()) >= 3 else orig

if RUN_CONTAM:
    T = TASKS['MC-NFR']; df, labels = T['df'], T['labels']
    po = gen_run(f'{P2}/paraphrase.jsonl', [(str(g), PARA_PROMPT.format(t=df.at[g, 'text'])) for g in df.index],
                 80, True, 'Paraphrase')
    df_para = df.copy(); df_para['text'] = [clean_para(po[str(g)], df.at[g, 'text']) for g in df.index]
    df_para.assign(original=df['text']).to_csv(f'{OUT2}/P2_paraphrases.csv', index=False)
    for fold, (tr, te) in enumerate(cv_splits(df)):
        ctx = Ctx2(df.iloc[tr], df_para.iloc[te], labels, T['per_class'], 1000 + fold)
        run_jobs(f'{P2}/MC-NFR_PARA_B_fold{fold}.jsonl', jobs_for(ctx, ['ZS', 'SIM5']), labels, f'Paraphrase fold{fold}')
    items = []
    for src, D in (('orig', df), ('para', df_para)):
        for g in D.index:
            w = D.at[g, 'text'].split()
            if len(w) >= 10:
                items.append((f'{src}|{g}', ' '.join(w[:len(w) // 2])))
    co = gen_run(f'{P2}/completion.jsonl', items, 48, False, 'Memorization probe')
    print("✅ Part 4 complete")
""", 'gpu')

md("## 11. Part 5: Results, statistics, zip")
code(r"""
from sklearn.metrics import f1_score, accuracy_score
from scipy.stats import binomtest

def mf1(y, p, labels): return f1_score(y, p, labels=labels, average='macro', zero_division=0)
def mcnemar(y, a, b):
    y, a, b = map(np.array, (y, a, b)); ca, cb = a == y, b == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
def boot_ci(y, p, labels, B=1000, seed=0):
    y, p = np.array(y), np.array(p); rng = np.random.RandomState(seed)
    s = [mf1(y[b], p[b], labels) for b in (rng.randint(0, len(y), len(y)) for _ in range(B))]
    return np.percentile(s, 2.5), np.percentile(s, 97.5)

def recs(*paths):
    d = {}
    for p in paths: d.update(_load_done(p))
    return d
def probs(d, m, gs): return np.array([d[(m, int(g), 'p')]['p'] for g in gs])
def to_lab(P, labels): return np.array([labels[i] for i in np.asarray(P).argmax(1)])

def evaluate(task, labels, df, files_A, files_B, methods, ens, refs, reported=None):
    # files_A[s] / files_B[f]: list of jsonl paths; ens: {name: [methods]}; refs: comparison methods
    allm = methods + list(ens)
    A = {m: [] for m in allm}
    for s in SEEDS:
        tr, te = holdout_split(df, s); gs = df.index[te]; d = recs(*files_A(s)); y = df.loc[gs, 'label'].values
        for m in methods:
            if (m, int(gs[0]), 'p') in d: A[m].append(mf1(y, to_lab(probs(d, m, gs), labels), labels))
        for e, mm in ens.items():
            if all((m, int(gs[0]), 'p') in d for m in mm):
                A[e].append(mf1(y, to_lab(np.mean([probs(d, m, gs) for m in mm], 0), labels), labels))
    tA = pd.DataFrame([{'task': task, 'method': m, 'macro_f1_mean': round(np.mean(v), 4), 'macro_f1_std': round(np.std(v), 4),
                        'n_seeds': len(v), 'base_paper_reported': (reported or {}).get(m, '')} for m, v in A.items() if v])
    P, Y, NT = {m: [] for m in allm}, [], {m: [] for m in methods}
    for f, (tr, te) in enumerate(cv_splits(df)):
        gs = df.index[te]; d = recs(*files_B(f)); Y += list(df.loc[gs, 'label'])
        for m in methods:
            if (m, int(gs[0]), 'p') in d:
                P[m].append(probs(d, m, gs)); NT[m] += [d[(m, int(g), 'p')]['n'] for g in gs]
        for e, mm in ens.items():
            if all((m, int(gs[0]), 'p') in d for m in mm): P[e].append(np.mean([probs(d, m, gs) for m in mm], 0))
    Y = np.array(Y); PRED = {m: to_lab(np.vstack(v), labels) for m, v in P.items() if len(v) == CV_FOLDS}
    comps = [(m, r) for m in PRED for r in refs if r in PRED and m != r]
    raw = [mcnemar(Y, PRED[a], PRED[b]) for a, b in comps]; adj = holm(raw) if raw else []
    pm = {c: (r, a) for c, r, a in zip(comps, raw, adj)}
    rows = []
    for m in PRED:
        lo, hi = boot_ci(Y, PRED[m], labels)
        row = {'task': task, 'method': m, 'n': len(Y), 'macro_f1': round(mf1(Y, PRED[m], labels), 4),
               'ci95': f'[{lo:.3f}, {hi:.3f}]', 'accuracy': round(accuracy_score(Y, PRED[m]), 4),
               'avg_prompt_tokens': round(np.mean(NT[m])) if m in NT and NT[m] else ''}
        for r in refs:
            if (m, r) in pm: row[f'p_vs_{r}'] = f'{pm[(m, r)][0]:.2e}'; row[f'p_vs_{r}_holm'] = f'{pm[(m, r)][1]:.2e}'
        rows.append(row)
    pc = pd.DataFrame({m: f1_score(Y, PRED[m], labels=labels, average=None, zero_division=0).round(3) for m in PRED}, index=labels)
    return tA, pd.DataFrame(rows), pc, (Y, PRED)

RESULTS = {}
if RUN_SEC:
    T = TASKS['Sec']
    zsf = f'{P2}/Sec_ZS.jsonl'
    RESULTS['Sec'] = evaluate('Sec', T['labels'], T['df'],
        lambda s: [zsf, f'{P2}/Sec_A_seed{s}.jsonl'], lambda f: [zsf, f'{P2}/Sec_B_fold{f}.jsonl'],
        ['ZS'] + SEC_METHODS, {'ENS(SIM3,SIM5,SIM-BAL-TFIDF)': ['SIM3', 'SIM5', 'SIM-BAL-TFIDF']}, ['ZS', 'RAND5'],
        reported={'ZS': 0.58, 'RAND1': 0.65, 'RAND3': 0.43, 'RAND5': 0.48})
if RUN_TKC:
    T = TASKS['MC-NFR']; zsf = f'{WORK}/MC-NFR_ZS.jsonl'
    mcm = ['ZS', 'RAND5', 'SIM3', 'SIM5', 'SIM-BAL', 'SIM-BAL-TFIDF'] + MC_NEW + \
          (['OSF-ZS', 'OSF-RAND1', 'OSF-RAND3', 'OSF-RAND5'] if OSF_MC_INSTRUCTION.strip() else [])
    RESULTS['MC-NFR'] = evaluate('MC-NFR', T['labels'], T['df'],
        lambda s: [zsf, f'{WORK}/MC-NFR_A_seed{s}.jsonl', f'{P2}/MC-NFR_A_seed{s}.jsonl'],
        lambda f: [zsf, f'{WORK}/MC-NFR_B_fold{f}.jsonl', f'{P2}/MC-NFR_B_fold{f}.jsonl'],
        mcm, {'ENS(SIM5,TKC-EMB3,TKC-LLM3)': ['SIM5', 'TKC-EMB3', 'TKC-LLM3'],
              'ENS(SIM3,SIM5,TKC-EMB3,TKC-LLM3,TKC-LLM3x2)': ['SIM3', 'SIM5', 'TKC-EMB3', 'TKC-LLM3', 'TKC-LLM3x2']},
        ['ZS', 'RAND5', 'SIM5'], reported={'ZS': 0.68, 'RAND5': 0.80})
for task, (tA, tB, pc, _) in RESULTS.items():
    tA.to_csv(f'{OUT2}/P2_{task}_A_holdout.csv', index=False); tB.to_csv(f'{OUT2}/P2_{task}_B_cv10.csv', index=False)
    pc.to_csv(f'{OUT2}/P2_{task}_per_class.csv')
    print(f"===== {task}: Part A (5 seeds)"); display(tA); print(f"===== {task}: Part B (10-fold)"); display(tB)
""")
code(r"""
# Cross-dataset table
if RUN_SBDPLUS:
    yX = x_test['label'].values; gsX = x_test.index
    d = recs(f'{WORK}/X_test_ZS.jsonl', f'{WORK}/X_test_SRC.jsonl', f'{WORK}/X_test_SBD.jsonl', f'{P2}/X2_test.jsonl')
    PX = {m: probs(d, m, gsX) for m in ['ZS', 'SRC-SIM-BAL', 'SBD', 'SBD+', 'SBD+-TKC-LLM3'] if ('' or (m, int(gsX[0]), 'p') in d)}
    PX['ENS(SBD,SBD+,SBD+-TKC-LLM3)'] = np.mean([PX['SBD'], PX['SBD+'], PX['SBD+-TKC-LLM3']], 0)
    XP = {m: to_lab(v, X_LABELS) for m, v in PX.items()}
    comps = [(m, r) for m in XP for r in ('ZS', 'SBD') if m not in (r, 'ZS')]
    raw = [mcnemar(yX, XP[a], XP[b]) for a, b in comps]; adj = holm(raw)
    rows = []
    for m in XP:
        lo, hi = boot_ci(yX, XP[m], X_LABELS, B=300)
        rows.append({'method': m, 'n': len(yX), 'macro_f1': round(mf1(yX, XP[m], X_LABELS), 4), 'ci95': f'[{lo:.3f}, {hi:.3f}]',
                     'weighted_f1': round(f1_score(yX, XP[m], labels=X_LABELS, average='weighted', zero_division=0), 4),
                     'accuracy': round(accuracy_score(yX, XP[m]), 4)})
    tX = pd.DataFrame(rows)
    tXp = pd.DataFrame([{'comparison': f'{a} vs {b}', 'p': f'{r:.2e}', 'p_holm': f'{q:.2e}'} for (a, b), r, q in zip(comps, raw, adj)])
    pcX = pd.DataFrame({m: f1_score(yX, XP[m], labels=X_LABELS, average=None, zero_division=0).round(3) for m in XP}, index=X_LABELS)
    pcX['support'] = pd.Series(yX).value_counts().reindex(X_LABELS).values
    tX.to_csv(f'{OUT2}/P2_cross.csv', index=False); tXp.to_csv(f'{OUT2}/P2_cross_tests.csv', index=False)
    pcX.to_csv(f'{OUT2}/P2_cross_per_class.csv')
    display(tX); display(tXp); display(pcX)
""")
code(r"""
# Contamination table
if RUN_CONTAM:
    T = TASKS['MC-NFR']; df, labels = T['df'], T['labels']
    Y, PO, PP = [], {m: [] for m in ('ZS', 'SIM5')}, {m: [] for m in ('ZS', 'SIM5')}
    for f, (tr, te) in enumerate(cv_splits(df)):
        gs = df.index[te]; Y += list(df.loc[gs, 'label'])
        do = recs(f'{WORK}/MC-NFR_ZS.jsonl', f'{WORK}/MC-NFR_B_fold{f}.jsonl'); dp = recs(f'{P2}/MC-NFR_PARA_B_fold{f}.jsonl')
        for m in PO: PO[m] += list(to_lab(probs(do, m, gs), labels)); PP[m] += list(to_lab(probs(dp, m, gs), labels))
    rows = []
    for m in PO:
        a, b = mf1(Y, PO[m], labels), mf1(Y, PP[m], labels)
        rows.append({'check': f'Classification {m}', 'original': round(a, 4), 'paraphrased': round(b, 4), 'difference': round(b - a, 4)})
    co = gen_run(f'{P2}/completion.jsonl', [], 48, False, 'probe')
    src = {'orig': df, 'para': df_para}; sc = {'orig': [], 'para': []}
    for key, out in co.items():
        s, g = key.split('|'); w = src[s].at[int(g), 'text'].split()
        sc[s].append(rougeL(' '.join(w[len(w) // 2:]), out))
    for s in sc:
        sc[s] = np.array(sc[s])
    rows.append({'check': 'Completion ROUGE-L (mean)', 'original': round(sc['orig'].mean(), 4),
                 'paraphrased': round(sc['para'].mean(), 4), 'difference': round(sc['para'].mean() - sc['orig'].mean(), 4)})
    rows.append({'check': 'Completion ROUGE-L >= 0.5 (share)', 'original': round((sc['orig'] >= 0.5).mean(), 4),
                 'paraphrased': round((sc['para'] >= 0.5).mean(), 4), 'difference': ''})
    rows.append({'check': 'Completion ROUGE-L >= 0.9 (near-verbatim share)', 'original': round((sc['orig'] >= 0.9).mean(), 4),
                 'paraphrased': round((sc['para'] >= 0.9).mean(), 4), 'difference': ''})
    tC = pd.DataFrame(rows); tC.to_csv(f'{OUT2}/P2_contamination.csv', index=False); display(tC)
""")
code(r"""
with open(f'{OUT2}/run_info_phase2.json', 'w') as f:
    json.dump({'model': USED_MODEL, 'embedding': EMB_ID, 'seeds': SEEDS, 'cv_folds': CV_FOLDS, 'sec_methods': SEC_METHODS,
               'mc_new': MC_NEW, 'osf_prompt_used': bool(OSF_MC_INSTRUCTION.strip()), 'sec_n': int(len(sec)),
               'sec_files': [os.path.basename(f) for f in SEC_FILES]}, f, indent=1)
zpath = '/content/phase2_results.zip'
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for fn in glob.glob(f'{OUT2}/*'): z.write(fn, 'results/' + os.path.basename(fn))
    for fn in glob.glob(f'{P2}/*.jsonl'): z.write(fn, 'predictions/' + os.path.basename(fn))
print("Zip ready:", zpath, round(os.path.getsize(zpath) / 1e6, 1), "MB")
""")
code(r"""
from google.colab import files
files.download('/content/phase2_results.zip')
""", 'colab')
md("## ✅ Ho gaya! `phase2_results.zip` Claude ko bhej dein. (Drive ke `topic1_llama/phase2` mein bhi sab save hai.)")

nb = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
      'metadata': {'accelerator': 'GPU', 'colab': {'provenance': []},
                   'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}}
json.dump(nb, open(sys.argv[1], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('written', len(cells), 'cells')
