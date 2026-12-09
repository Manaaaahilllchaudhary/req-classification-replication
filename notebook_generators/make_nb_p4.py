import json, sys

P3NB = json.load(open('/home/claude/datasets/Notebook_Topic1_Phase3.ipynb'))
S = lambda i: ''.join(P3NB['cells'][i]['source'])

cells = []
def _src(s):
    L = s.strip('\n').split('\n'); return [l + '\n' for l in L[:-1]] + [L[-1]]
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': _src(s)})
def code(s, tag=None):
    cells.append({'cell_type': 'code', 'metadata': ({'tags': [tag]} if tag else {}),
                  'execution_count': None, 'outputs': [], 'source': _src(s)})

md(r"""
# Topic 1: Phase 4 (Generalization), 2 aur open models
**Main model Llama-3.2-3B hi hai.** Ye notebook sirf ye dikhata hai ke hamari findings doosre models par bhi sach hain ya nahi
(ma'am ki ijazat se). Llama ke purane results ko ye notebook nahi chhedta; sab kuch `topic1_llama/phase4/<model>` mein save hota hai.

| Model | Size | T4 par |
|---|---|---|
| Qwen2.5-7B-Instruct | 7B | 4-bit (bitsandbytes) |
| Mistral-7B-Instruct-v0.3 | 7B | 4-bit (bitsandbytes) |

Har model par (Llama wale bilkul same splits, prompts aur examples):
1. **PROMISE (FR-NFR, MC-NFR, SecReq), 10-fold:** ZS, DEF-ZS, RAND5, SIM5
2. **StackOverflow (3,000 subset, ablation wala hi):** ZS, DEF-ZS, PROMISE examples, SBD, SBD+
3. **PURE + GitHub issues:** ZS, DEF-ZS, PROMISE examples, SBD, SBD+

**Waqt:** har model ~2–3 ghante (T4). **Runtime → T4 GPU → Run all.** Pehle Qwen chalega, phir Mistral.
Beech mein ruk jaye ya GPU limit aaye → baad mein dobara **Run all** (jo ho chuka, skip hoga; jo model complete ho chuka, load bhi nahi hoga).
Aakhir mein `phase4_results.zip` download hogi → **Claude ko bhej dein.**
""")

md("## 0. Setup")
code(S(2).replace('!pip -q install sentence-transformers', '!pip -q install sentence-transformers bitsandbytes'), 'colab')
md("## 1. Settings")
code(S(4) + r"""

P4 = f'{WORK}/phase4'; OUT4 = f'{P4}/results'; os.makedirs(OUT4, exist_ok=True)
MODELS = {'Qwen2.5-7B': 'Qwen/Qwen2.5-7B-Instruct',
          'Mistral-7B': 'unsloth/mistral-7b-instruct-v0.3'}      # Mistral ki official copy jaisi, token ke baghair
RUN_MODELS = ['Qwen2.5-7B', 'Mistral-7B']      # sirf ek chalana ho to list se doosra hata dein
PROMISE_METHODS = ['ZS', 'DEF-ZS', 'RAND5', 'SIM5']
BATCH = 8
""")
md("## 2. Data"); code(S(6)); code(S(7)); code(S(8))
md("## 3. Prompts"); code(S(10)); code(S(11)); code(S(12))
md("## 4. Embeddings"); code(S(15), 'gpu')
md("## 5. Model loading + scoring (4-bit)")
code(r"""
import gc
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
tok = llm = None; USED_MODEL = None; _LBL = {}

def load_model(mid):
    global tok, llm, USED_MODEL, _LBL
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(mid)
    llm = AutoModelForCausalLM.from_pretrained(mid, quantization_config=q, device_map='cuda', dtype=torch.float16)
    tok.padding_side = 'left'
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    llm.eval(); USED_MODEL = mid; _LBL = {}

def unload_model():
    global llm
    llm = None; gc.collect(); torch.cuda.empty_cache()

def chat(p):
    return tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)

def n_tokens(p):
    return len(tok(chat(p), add_special_tokens=False)['input_ids'])

def label_ids(labels):
    k = tuple(labels)
    if k not in _LBL:
        seqs = [tok.encode(l, add_special_tokens=False) for l in labels]
        first = [s[0] for s in seqs]
        _LBL[k] = (first if len(set(first)) == len(first) else None, seqs)
    return _LBL[k]

def _fwd(keep, **kw):
    try:
        return llm(**kw, logits_to_keep=keep).logits
    except TypeError:
        return llm(**kw).logits[:, -keep:, :]

@torch.no_grad()
def score(prompts, labels):
    first, seqs = label_ids(labels)
    texts = [chat(p) for p in prompts]
    if first is not None:
        enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(llm.device)
        lg = _fwd(1, **enc)[:, -1, :].float()
        return torch.softmax(lg[:, first], dim=-1).cpu().numpy()
    # fallback (batched): poore label ki log-likelihood
    K = max(map(len, seqs)); rows = []
    for t in texts:
        b = tok.encode(t, add_special_tokens=False)
        rows += [(b, s) for s in seqs]
    sc = np.zeros(len(rows)); CH = max(1, BATCH * 2)
    for i in range(0, len(rows), CH):
        ch = rows[i:i + CH]; L = max(len(b) + len(s) for b, s in ch)
        ids = torch.full((len(ch), L), tok.pad_token_id); att = torch.zeros_like(ids)
        for r, (b, s) in enumerate(ch):
            q = b + s; ids[r, L - len(q):] = torch.tensor(q); att[r, L - len(q):] = 1
        lp = torch.log_softmax(_fwd(K + 1, input_ids=ids.cuda(), attention_mask=att.cuda()).float(), -1)
        for r, (b, s) in enumerate(ch):
            sc[i + r] = sum(lp[r, K - len(s) + j, s[j]].item() for j in range(len(s)))
    sc = sc.reshape(len(texts), len(seqs)); e = np.exp(sc - sc.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)
""", 'gpu')
md("## 6. Example selection + runner"); code(S(17)); code(S(18)); code(S(19)); code(S(20))

md("## 7. Run ⏳ (har model ~2–3 ghante)")
code(r"""
_, _sub = train_test_split(np.arange(len(x_test)), test_size=ABL_N, stratify=x_test['label'], random_state=7)
XS = x_test.iloc[np.sort(_sub)]          # Phase 3 ablation wala hi 3,000 subset

def run_model(short):
    D = f'{P4}/{short}'; os.makedirs(D, exist_ok=True)
    if os.path.exists(f'{D}/_DONE'):
        print(f'{short}: pehle hi complete, skip'); return
    t0 = time.time(); print(f'========== {short}: loading {MODELS[short]} (4-bit)')
    load_model(MODELS[short])
    for nm, labs in [('FR-NFR', TASKS['FR-NFR']['labels']), ('MC-NFR', MC_LABELS), ('Sec', ['Security', 'Non-security']),
                     ('NFR-SO', X_LABELS), ('PURE/Issues', D_LABELS)]:
        print(f'   {nm}: ', 'first-token scoring' if label_ids(labs)[0] else 'full-label scoring')
    p = score([build_prompt("The system shall encrypt all passwords.", MC_LABELS, [])], MC_LABELS)[0]
    print('   Test:', MC_LABELS[int(p.argmax())], round(float(p.max()), 3))
    # 1) PROMISE tasks, 10-fold (Llama wale hi folds aur examples)
    for task in ['MC-NFR', 'FR-NFR', 'Sec']:
        if task not in TASKS: continue
        T = TASKS[task]; df, labels = T['df'], T['labels']
        for fold, (tr, te) in enumerate(cv_splits(df)):
            ctx = Ctx2(df.iloc[tr], df.iloc[te], labels, T['per_class'], 1000 + fold)
            run_jobs(f'{D}/{task}_B_fold{fold}.jsonl', jobs_for(ctx, PROMISE_METHODS), labels, f'{short} {task} fold{fold}')
    # 2) StackOverflow: SBD/SBD+ banks (3,000 unlabeled pool) + 3,000 test subset
    Pn, banks, _ = label_pool(f'{D}/NFRSO', x_pool[['text', 'label']].reset_index(drop=True), X_LABELS, BANK_PER_CLASS)
    pd.DataFrame(purity_rows('NFR-SO', banks, X_LABELS)).assign(model=short).to_csv(f'{D}/bank_purity_NFRSO.csv', index=False)
    run_jobs(f'{D}/XS_ZS.jsonl', [('ZS', g, 'p', build_prompt(XS.at[g, 'text'], X_LABELS, [])) for g in XS.index], X_LABELS, f'{short} NFR-SO ZS')
    run_jobs(f'{D}/XS_DEFZS.jsonl', [('DEF-ZS', g, 'p', build_prompt_def(XS.at[g, 'text'], X_LABELS, [])) for g in XS.index], X_LABELS, f'{short} NFR-SO DEF-ZS')
    run_jobs(f'{D}/XS_SRC.jsonl', named_jobs(Ctx2(x_src, XS, X_LABELS, 1, 0), [('SRC-SIM-BAL', 'SBD+')]), X_LABELS, f'{short} NFR-SO PROMISE examples')
    run_jobs(f'{D}/XS_SBD.jsonl', named_jobs(Ctx2(as_pool(banks['Bank-0 (SBD)'][0], 'l1'), XS, X_LABELS, 1, 0), [('SBD', 'SBD+')]), X_LABELS, f'{short} NFR-SO SBD')
    run_jobs(f'{D}/XS_SBDplus.jsonl', named_jobs(Ctx2(as_pool(banks['Bank-2 (SBD+)'][0], 'l3'), XS, X_LABELS, 1, 0), [('SBD+', 'SBD+')]), X_LABELS, f'{short} NFR-SO SBD+')
    # 3) PURE + GitHub issues (transductive, labels kabhi use nahi hote)
    pur = []
    for name, Dm in DOMAINS.items():
        tag = f'{D}/{name}'; P = Dm['pool'].reset_index(drop=True); labels = D_LABELS
        Pl, banks, _ = label_pool(tag, P, labels, Dm['k']); pur += purity_rows(name, banks, labels)
        test = P[Dm['test']]
        run_jobs(f'{tag}_test_DEFZS.jsonl', [('DEF-ZS', g, 'p', build_prompt_def(test.at[g, 'text'], labels, [])) for g in test.index], labels, f'{short} {name} DEF-ZS')
        run_jobs(f'{tag}_test_SRC.jsonl', named_jobs(Ctx2(d_src, test, labels, 1, 0), [('SRC-SIM-BAL', 'SBD+')]), labels, f'{short} {name} PROMISE examples')
        run_jobs(f'{tag}_test_SBD.jsonl', named_jobs(Ctx2(as_pool(banks['Bank-0 (SBD)'][0], 'l1'), test, labels, 1, 0, exclude_same=True),
                                                     [('SBD', 'SBD+')]), labels, f'{short} {name} SBD')
        run_jobs(f'{tag}_test_SBDplus.jsonl', named_jobs(Ctx2(as_pool(banks['Bank-2 (SBD+)'][0], 'l3'), test, labels, 1, 0, exclude_same=True),
                                                         [('SBD+', 'SBD+')]), labels, f'{short} {name} SBD+')
    pd.DataFrame(pur).assign(model=short).to_csv(f'{D}/bank_purity_domains.csv', index=False)
    open(f'{D}/_DONE', 'w').write(MODELS[short])
    print(f'✅ {short} complete in {(time.time() - t0) / 60:.0f} min')
    unload_model()

for short in RUN_MODELS:
    run_model(short)
""", 'gpu')

md("## 8. Results: Llama vs Qwen vs Mistral")
code(S(32))
code(r"""
LLAMA = 'Llama-3.2-3B (main)'
def files_for(model, dataset, f=None):
    # har model/dataset ke prediction files
    if model == LLAMA:
        if dataset in ('MC-NFR', 'FR-NFR', 'Sec'):
            zs = f'{WORK}/{dataset}_ZS.jsonl' if dataset != 'Sec' else f'{WORK}/phase2/Sec_ZS.jsonl'
            b1 = f'{WORK}/{dataset}_B_fold{f}.jsonl' if dataset != 'Sec' else f'{WORK}/phase2/Sec_B_fold{f}.jsonl'
            dz = f'{WORK}/phase2/MC-NFR_B_fold{f}.jsonl' if dataset == 'MC-NFR' else f'{WORK}/phase3/{dataset}_B_fold{f}.jsonl'
            return [zs, b1, dz]
        if dataset == 'NFR-SO':
            return [f'{WORK}/X_test_ZS.jsonl', f'{WORK}/X_test_SRC.jsonl', f'{WORK}/X_test_SBD.jsonl', f'{WORK}/phase2/X2_test.jsonl', f'{WORK}/phase3/X_test_DEFZS.jsonl']
        t = f'{WORK}/phase3/{dataset}'
        return [f'{t}_pool_ZS.jsonl', f'{t}_test_DEFZS.jsonl', f'{t}_test_SRC.jsonl', f'{t}_test_SBD.jsonl', f'{t}_test_SBDplus.jsonl']
    D = f'{P4}/{model}'
    if dataset in ('MC-NFR', 'FR-NFR', 'Sec'): return [f'{D}/{dataset}_B_fold{f}.jsonl']
    if dataset == 'NFR-SO': return [f'{D}/XS_{s}.jsonl' for s in ('ZS', 'DEFZS', 'SRC', 'SBD', 'SBDplus')]
    t = f'{D}/{dataset}'
    return [f'{t}_pool_ZS.jsonl', f'{t}_test_DEFZS.jsonl', f'{t}_test_SRC.jsonl', f'{t}_test_SBD.jsonl', f'{t}_test_SBDplus.jsonl']

def collect(model, dataset):
    # returns y, {method: predicted labels}
    if dataset in ('MC-NFR', 'FR-NFR', 'Sec'):
        T = TASKS[dataset]; df, labels = T['df'], T['labels']; y = []; P = {m: [] for m in PROMISE_METHODS}
        for f, (tr, te) in enumerate(cv_splits(df)):
            gs = df.index[te]; d = recs(*files_for(model, dataset, f)); y += list(df.loc[gs, 'label'])
            for m in PROMISE_METHODS: P[m] += list(to_lab(probs(d, m, gs), labels))
        return np.array(y), {m: np.array(v) for m, v in P.items()}, labels
    if dataset == 'NFR-SO':
        gs = XS.index; d = recs(*files_for(model, dataset)); labels = X_LABELS
        return XS['label'].values, {m: to_lab(probs(d, m, gs), labels) for m in ['ZS', 'DEF-ZS', 'SRC-SIM-BAL', 'SBD', 'SBD+']}, labels
    Dm = DOMAINS[dataset]; P = Dm['pool'].reset_index(drop=True); test = P[Dm['test']]; d = recs(*files_for(model, dataset))
    return test['label'].values, {m: to_lab(probs(d, m, test.index), D_LABELS) for m in ['ZS', 'DEF-ZS', 'SRC-SIM-BAL', 'SBD', 'SBD+']}, D_LABELS

COMPS = {'MC-NFR': [('DEF-ZS', 'ZS'), ('SIM5', 'RAND5'), ('SIM5', 'ZS')], 'FR-NFR': [('DEF-ZS', 'ZS'), ('SIM5', 'RAND5'), ('RAND5', 'ZS')],
         'Sec': [('DEF-ZS', 'ZS'), ('SIM5', 'RAND5'), ('SIM5', 'ZS')]}
for ds in ('NFR-SO', 'PURE', 'Issues'):
    COMPS[ds] = [('DEF-ZS', 'ZS'), ('SBD+', 'ZS'), ('SBD+', 'SBD'), ('SBD+', 'SRC-SIM-BAL')]

rows, crow = [], []
models = [LLAMA] + [m for m in MODELS if os.path.exists(f'{P4}/{m}/_DONE')]
for model in models:
    for ds in ['FR-NFR', 'MC-NFR', 'Sec', 'NFR-SO', 'PURE', 'Issues']:
        try:
            y, P, labels = collect(model, ds)
        except Exception as e:
            print(f'skip {model} {ds}: {str(e)[:80]}'); continue
        for m, p in P.items():
            rows.append({'model': model, 'dataset': ds, 'n': len(y), 'method': m, 'macro_f1': round(mf1(y, p, labels), 4),
                         'weighted_f1': round(f1_score(y, p, labels=labels, average='weighted', zero_division=0), 4),
                         'accuracy': round(accuracy_score(y, p), 4)})
        raw = [mcnemar(y, P[a], P[b]) for a, b in COMPS[ds]]; adj = holm(raw)
        for (a, b), r, q in zip(COMPS[ds], raw, adj):
            dlt = mf1(y, P[a], labels) - mf1(y, P[b], labels)
            crow.append({'model': model, 'dataset': ds, 'comparison': f'{a} vs {b}', 'delta_macro_f1': round(dlt, 4),
                         'p_holm': f'{q:.2e}', 'holds': 'YES' if (dlt > 0 and q < 0.05) else ('same direction (n.s.)' if dlt > 0 else 'NO')})
R = pd.DataFrame(rows); C = pd.DataFrame(crow)
R.to_csv(f'{OUT4}/P4_all_results.csv', index=False); C.to_csv(f'{OUT4}/P4_comparisons.csv', index=False)
W = R.pivot_table(index=['dataset', 'method'], columns='model', values='macro_f1').round(3)
W.to_csv(f'{OUT4}/P4_macro_f1_wide.csv'); display(W); display(C)
pur = [pd.read_csv(f) for f in glob.glob(f'{P4}/*/bank_purity_*.csv')]
if pur: pd.concat(pur).to_csv(f'{OUT4}/P4_bank_purity.csv', index=False)
""")
code(r"""
with open(f'{OUT4}/run_info_phase4.json', 'w') as f:
    json.dump({'models': MODELS, 'done': [m for m in MODELS if os.path.exists(f'{P4}/{m}/_DONE')], 'quantization': '4-bit nf4 (bitsandbytes)',
               'xs_n': len(XS), 'promise_methods': PROMISE_METHODS}, f, indent=1)
zpath = '/content/phase4_results.zip'
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for fn in glob.glob(f'{OUT4}/*'): z.write(fn, 'results/' + os.path.basename(fn))
    for fn in glob.glob(f'{P4}/*/*.jsonl'): z.write(fn, 'predictions/' + fn.split('/')[-2] + '/' + os.path.basename(fn))
print("Zip ready:", zpath, round(os.path.getsize(zpath) / 1e6, 1), "MB")
""")
code("from google.colab import files\nfiles.download('/content/phase4_results.zip')", 'colab')
md("## ✅ Ho gaya! `phase4_results.zip` Claude ko bhej dein.")

nb = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
      'metadata': {'accelerator': 'GPU', 'colab': {'provenance': []},
                   'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}}
json.dump(nb, open(sys.argv[1], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('written', len(cells), 'cells')
