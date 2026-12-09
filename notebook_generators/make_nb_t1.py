import json, sys

cells = []
def _src(s):
    L = s.strip('\n').split('\n'); return [l + '\n' for l in L[:-1]] + [L[-1]]
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': _src(s)})
def code(s, tag=None):
    cells.append({'cell_type': 'code', 'metadata': ({'tags': [tag]} if tag else {}),
                  'execution_count': None, 'outputs': [], 'source': _src(s)})

md(r"""
# Topic 1 — Final Experiments (Llama-3.2-3B-Instruct)
**Base paper:** Binkhonain & Alfayez (2025), *Are prompts all you need?*, Requirements Engineering (Springer).

Ye notebook **saare experiments khud chalata hai**. Aapko sirf **Runtime → Run all** dabana hai.

| Part | Kya hota hai | Waqt (T4 GPU) |
|---|---|---|
| A | PROMISE par base paper ka setup (8:1:1 split, 5 seeds) + hamare example-selection methods | ~20–40 min |
| B | PROMISE par 10-fold cross-validation (har requirement ek dafa test), statistics ke liye | ~20–40 min |
| C | Cross-dataset PROMISE → NFR-SO (14,434 sawal) + SBD | ~1–1.5 ghanta |
| D | Saari tables, statistical tests, confusion matrices → **ek zip file** | 2 min |

**Model wahi hai jo base paper ka hai** (Llama-3.2-3B-Instruct). **Prompt bhi base paper ka hai** (unki Table 1). Sirf examples chunne ka tareeqa badla hai.

### Shuru karne se pehle (sirf ek dafa)
1. **Runtime → Change runtime type → T4 GPU → Save**
2. Hugging Face token (Llama ke liye):
   - huggingface.co par account → https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct par **"Agree and access"**
   - Settings → Access Tokens → **New token (Read)**
   - Colab mein left side **🔑 Secrets** → Name: `HF_TOKEN`, Value: token → **Notebook access ON**
   - *(Agar token nahi hai to notebook same weights wali public copy use karega aur bata dega.)*
3. Google Drive ke `research_paper` folder mein `PROMISE_NFR_dataset.csv` aur `NFR_SO_dataset.csv` hon (pehle se hain).

**Beech mein ruk jaaye** (GPU limit, internet, laptop sleep) → bas dobara **Run all**. Jo ho chuka hai wo skip hoga.

**Aakhir mein** `topic1_results.zip` download hogi → **Claude ko bhej dein.**
""")

md("## 0. Setup")
code(r"""
!pip -q install -U transformers accelerate sentence-transformers scikit-learn scipy
from google.colab import drive, userdata
drive.mount('/content/drive', force_remount=True)
import os, torch
BASE = '/content/drive/MyDrive/research_paper'
try:
    HF_TOKEN = userdata.get('HF_TOKEN')
except Exception:
    HF_TOKEN = None
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NAHI MILA -> Runtime -> T4 GPU")
print("HF token:", "mila" if HF_TOKEN else "nahi mila (public copy use hogi)")
""", 'colab')

md("## 1. Settings")
code(r"""
import os, glob, json, time, re, math, zipfile
import numpy as np, pandas as pd

WORK = f'{BASE}/topic1_llama'            # saari predictions yahan save hongi
OUT  = f'{WORK}/results'                 # tables / figures
os.makedirs(OUT, exist_ok=True)

MODEL_ID  = 'meta-llama/Llama-3.2-3B-Instruct'   # base paper ka model
MIRROR_ID = 'unsloth/Llama-3.2-3B-Instruct'      # same weights, token ke baghair
EMB_ID    = 'sentence-transformers/all-MiniLM-L6-v2'

SEEDS = [0, 1, 2, 3, 4]      # Part A: base-paper style 8:1:1 splits
CV_FOLDS = 10                # Part B
RUN_A, RUN_B, RUN_C = True, True, True
BATCH = 8                    # "CUDA out of memory" aaye to 4 kar dein
BANK_PER_CLASS = 20          # SBD bank size per class

IN_METHODS = ['RAND1', 'RAND3', 'RAND5', 'BAL-RAND', 'SIM3', 'SIM5', 'SIM-BAL', 'SIM-BAL-TFIDF']
CALIB      = ['RAND5', 'BAL-RAND', 'SIM-BAL']     # + zero-shot: contextual calibration bhi
X_METHODS  = ['SRC-SIM-BAL', 'SBD-TOP7', 'SBD']   # cross-dataset (zero-shot alag se)
""")

md("## 2. Data")
code(r"""
promise = pd.read_csv(sorted(glob.glob(f'{BASE}/PROMISE*.csv'))[0])
nfrso   = pd.read_csv(sorted(glob.glob(f'{BASE}/NFR_SO*.csv'))[0])
promise['text'] = promise['RequirementText'].astype(str).str.strip()
nfrso['text']   = nfrso['RequirementText'].astype(str).str.strip()

NAME = {'A': 'Availability', 'FT': 'Fault tolerance', 'L': 'Legal', 'LF': 'Look and feel', 'MN': 'Maintainability',
        'O': 'Operational', 'PE': 'Performance', 'SC': 'Scalability', 'SE': 'Security', 'US': 'Usability',
        'PO': 'Portability'}

TASKS = {}
fr = promise.copy(); fr['label'] = np.where(fr['class'] == 'F', 'Functional', 'Non-functional')
TASKS['FR-NFR'] = dict(df=fr[['text', 'label']].reset_index(drop=True),
                       labels=['Functional', 'Non-functional'], per_class=2)
mc = promise[~promise['class'].isin(['F', 'PO'])].copy(); mc['label'] = mc['class'].map(NAME)
MC_LABELS = [NAME[c] for c in ['A', 'FT', 'L', 'LF', 'MN', 'O', 'PE', 'SC', 'SE', 'US']]
TASKS['MC-NFR'] = dict(df=mc[['text', 'label']].reset_index(drop=True), labels=MC_LABELS, per_class=1)

# Cross-dataset (Notebook 3/4 jaisa hi pool aur test, taake pilot se compare ho)
SH = ['A', 'PE', 'MN', 'PO', 'SC', 'SE', 'FT']
X_LABELS = [NAME[c] for c in SH]
so_map = {'Availability': 'Availability', 'Performance': 'Performance', 'Maintainability': 'Maintainability',
          'Portability': 'Portability', 'Scalability': 'Scalability', 'Security': 'Security',
          'Fault Tolerance': 'Fault tolerance'}
nfrso['label'] = nfrso['ClassName'].map(so_map)
x_src = promise[promise['class'].isin(SH)].copy(); x_src['label'] = x_src['class'].map(NAME)
x_src = x_src[['text', 'label']].reset_index(drop=True)
small = nfrso.groupby('ClassName').sample(n=70, random_state=42)
x_pool = (nfrso[~nfrso['number'].isin(small['number'])].sample(n=3000, random_state=42)
          [['text', 'label']].reset_index(drop=True))
pool_numbers = set(nfrso[~nfrso['number'].isin(small['number'])].sample(n=3000, random_state=42)['number'])
x_test = nfrso[~nfrso['number'].isin(pool_numbers)][['text', 'label']].reset_index(drop=True)

for t, d in TASKS.items():
    print(t, len(d['df']), d['df']['label'].value_counts().to_dict())
print('Cross: source', len(x_src), '| unlabeled pool', len(x_pool), '| test', len(x_test))
""")

md(r"""
## 3. Prompt (base paper Table 1 ke mutabiq)
Zero-shot aur few-shot dono base paper ke wording mein. Hum sirf **examples** badalte hain.
""")
code(r"""
def task_desc(labels):
    if len(labels) == 2:
        return (f"You will be provided with a requirement statement, and your task is to classify it as either "
                f"{labels[0]} or {labels[1]}. Return only the class label, with no additional text.")
    return ("You will be provided with a requirement statement, and your task is to classify it into one of the "
            "following classes: " + ", ".join(labels) + ". Return only the class label, with no additional text.")

def build_prompt(text, labels, examples):
    d = task_desc(labels)
    if not examples:
        return f"{d}\n\nRequirement: {text}\nClass →"
    ex = "\n".join(f"Requirement {j + 1}: {t}\nClass → {l}" for j, (t, l) in enumerate(examples))
    return f"{d}\nHere are some examples:\n{ex}\n\nNow classify: {text}\nClass →"

CF_TEXT = "N/A"    # contextual calibration ka content-free input
print(build_prompt("The system shall refresh the display every 60 seconds.", TASKS['FR-NFR']['labels'],
                   [("The product will be able to delete conference rooms.", "Functional")]))
""")

md(r"""
## 4. Model + scoring
Model se text likhwane ke bajaye, har label ki **probability** nikali jaati hai. Is se model hamesha ek valid label deta hai, aur confidence bhi milta hai (SBD aur calibration ke liye). Ye har method ke liye same hai, is liye comparison fair hai.
""")
code(r"""
from transformers import AutoTokenizer, AutoModelForCausalLM

def _load(mid, token):
    t = AutoTokenizer.from_pretrained(mid, token=token)
    m = AutoModelForCausalLM.from_pretrained(mid, token=token, torch_dtype=torch.float16, device_map='cuda')
    return t, m
try:
    tok, llm = _load(MODEL_ID, HF_TOKEN); USED_MODEL = MODEL_ID
except Exception as e:
    print("Official model access nahi mila:", str(e)[:150])
    print("-> Same weights wali public copy use ho rahi hai:", MIRROR_ID)
    tok, llm = _load(MIRROR_ID, None); USED_MODEL = MIRROR_ID
tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = tok.eos_token
llm.eval()

def chat(p):
    return tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)

def n_tokens(p):
    return len(tok(chat(p), add_special_tokens=False)['input_ids'])

_LBL = {}
def label_ids(labels):
    k = tuple(labels)
    if k not in _LBL:
        seqs = [tok.encode(l, add_special_tokens=False) for l in labels]
        first = [s[0] for s in seqs]
        _LBL[k] = (first if len(set(first)) == len(first) else None, seqs)
    return _LBL[k]

@torch.no_grad()
def score(prompts, labels):
    first, seqs = label_ids(labels)
    texts = [chat(p) for p in prompts]
    if first is not None:
        enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(llm.device)
        lg = llm(**enc).logits[:, -1, :].float()
        return torch.softmax(lg[:, first], dim=-1).cpu().numpy()
    out = []                                   # fallback: poore label ki log-likelihood
    for t in texts:
        base = tok.encode(t, add_special_tokens=False)
        rows = [base + s for s in seqs]; L = max(map(len, rows))
        ids = torch.full((len(rows), L), tok.pad_token_id); att = torch.zeros_like(ids)
        for r, b in enumerate(rows):
            ids[r, L - len(b):] = torch.tensor(b); att[r, L - len(b):] = 1
        lp = torch.log_softmax(llm(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float(), -1)
        sc = np.array([sum(lp[r, p, ids[r, p + 1]].item() for p in range(L - len(s) - 1, L - 1))
                       for r, s in enumerate(seqs)])
        e = np.exp(sc - sc.max()); out.append(e / e.sum())
    return np.array(out)

for t, d in [('FR-NFR', TASKS['FR-NFR']['labels']), ('MC-NFR', MC_LABELS), ('Cross', X_LABELS)]:
    print(t, 'first-token scoring' if label_ids(d)[0] else 'full-label scoring')
p = score([build_prompt("The system shall encrypt all passwords.", MC_LABELS, [])], MC_LABELS)[0]
print("Test:", MC_LABELS[int(p.argmax())], round(float(p.max()), 3), "| model:", USED_MODEL)
""", 'gpu')

code(r"""
from sentence_transformers import SentenceTransformer
_emb = SentenceTransformer(EMB_ID, device='cuda' if torch.cuda.is_available() else 'cpu')
def embed(texts):
    return _emb.encode(list(texts), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
""", 'gpu')

md(r"""
## 5. Example selection methods
| Method | Kya | Kyun |
|---|---|---|
| ZS | Koi example nahi | Base paper baseline |
| RAND1 / RAND3 / RAND5 | Random examples (har split ke liye fixed) | **Base paper ka tareeqa** |
| BAL-RAND | Har class ka 1 random example | Sirf "class coverage" ka asar |
| SIM3 / SIM5 | Sabse milte-julte 3/5 (embedding similarity) | Sirf "similarity" ka asar |
| **SIM-BAL** | Har class ka **sabse milta-julta** example | **Hamara main method** |
| SIM-BAL-TFIDF | Same, lekin TF-IDF similarity | Similarity measure ka asar |
| +CC | Contextual calibration (Zhao et al., ICML 2021) | Chhote model ka label-bias theek karna |

FR-NFR mein SIM-BAL har class ke **2** examples deta hai (kul 4), MC-NFR mein har class ka **1** (kul 10). Base paper ne kaha tha ke 10 examples prompt ko "overwhelm" karenge, lekin test nahi kiya. Hum test kar rahe hain.
""")
code(r"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class Ctx:
    def __init__(self, pool, test, labels, per_class, seed):
        self.pool, self.test, self.labels, self.m = pool.reset_index(drop=True), test, labels, per_class
        self.pos = {g: k for k, g in enumerate(test.index)}
        self.S = embed(test['text']) @ embed(self.pool['text']).T
        tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english').fit(self.pool['text'])
        self.S_tf = cosine_similarity(tf.transform(test['text']), tf.transform(self.pool['text']))
        P = self.pool
        self.rand = {k: list(P.sample(n=k, random_state=seed * 100 + k)[['text', 'label']].itertuples(index=False, name=None))
                     for k in (1, 3, 5, 7)}
        bal = [tuple(P[P['label'] == l].sample(n=1, random_state=seed)[['text', 'label']].iloc[0]) for l in labels
               if (P['label'] == l).any()]
        rng = np.random.RandomState(seed); rng.shuffle(bal); self.bal = bal

    def _bal(self, row, m):
        ex = []
        for l in self.labels:
            idx = np.where(self.pool['label'].values == l)[0]
            for j in idx[np.argsort(-row[idx])][:m]:
                ex.append((row[j], self.pool.at[j, 'text'], l))
        return [(t, l) for _, t, l in sorted(ex, key=lambda x: x[0])]      # sabse milta-julta aakhir mein

    def _top(self, row, k):
        top = np.argsort(-row)[:k][::-1]
        return [(self.pool.at[j, 'text'], self.pool.at[j, 'label']) for j in top]

    def examples(self, method, g):
        r = self.pos[g]
        if method == 'ZS': return []
        if method.startswith('RAND'): return self.rand[int(method[4:])]
        if method == 'BAL-RAND': return self.bal
        if method in ('SIM3', 'SIM5'): return self._top(self.S[r], int(method[3:]))
        if method == 'SIM-BAL': return self._bal(self.S[r], self.m)
        if method == 'SIM-BAL-TFIDF': return self._bal(self.S_tf[r], self.m)
        if method in ('SRC-SIM-BAL', 'SBD'): return self._bal(self.S[r], 1)
        if method == 'SBD-TOP7': return self._top(self.S[r], 7)
        raise ValueError(method)
""")

md("## 6. Runner (Drive mein save + resume + ETA)")
code(r"""
def _load_done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                d = json.loads(line); done[(d['m'], d['g'], d['k'])] = d
            except Exception:
                pass
    return done

def run_jobs(path, jobs, labels, tag):
    # jobs: list of (method, g, kind, prompt); kind 'p' = asal, 'cf' = content-free
    global BATCH
    done = _load_done(path)
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    if not todo:
        return done
    todo.sort(key=lambda j: len(j[3]))
    print(f"{tag}: {len(done)} saved, {len(todo)} baaki")
    t0, k = time.time(), 0
    with open(path, 'a') as f:
        while k < len(todo):
            chunk = todo[k:k + BATCH]
            try:
                probs = score([j[3] for j in chunk], labels)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); BATCH = max(1, BATCH // 2); print("OOM -> BATCH =", BATCH); continue
            for (m, g, kind, p), pr in zip(chunk, probs):
                rec = {'m': m, 'g': int(g), 'k': kind, 'p': [round(float(x), 6) for x in pr], 'n': n_tokens(p)}
                f.write(json.dumps(rec) + '\n'); done[(m, int(g), kind)] = rec
            f.flush(); k += len(chunk)
            if (k // BATCH) % 50 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"   {k}/{len(todo)} | {el / 60:.1f} min | baqi ~{el / k * (len(todo) - k) / 60:.0f} min")
    return done

def zs_jobs(task, df, labels):
    jobs = [('ZS', g, 'p', build_prompt(df.at[g, 'text'], labels, [])) for g in df.index]
    jobs.append(('ZS', -1, 'cf', build_prompt(CF_TEXT, labels, [])))
    return jobs

def split_jobs(ctx, methods):
    jobs = []
    for m in methods:
        for g in ctx.test.index:
            ex = ctx.examples(m, g)
            jobs.append((m, g, 'p', build_prompt(ctx.test.at[g, 'text'], ctx.labels, ex)))
            if m in CALIB:
                jobs.append((m, g, 'cf', build_prompt(CF_TEXT, ctx.labels, ex)))
    return jobs
""")

md("## 7. Part A + B: PROMISE (base paper setup + 10-fold CV) ⏳")
code(r"""
from sklearn.model_selection import train_test_split, StratifiedKFold

def holdout_split(df, seed):
    idx, y = np.arange(len(df)), df['label'].values
    trval, te = train_test_split(idx, test_size=0.1, stratify=y, random_state=seed)
    tr, va = train_test_split(trval, test_size=1 / 9, stratify=y[trval], random_state=seed)
    return tr, te

SPLITS = {}
for task, T in TASKS.items():
    df, labels = T['df'], T['labels']
    run_jobs(f'{WORK}/{task}_ZS.jsonl', zs_jobs(task, df, labels), labels, f'{task} ZS')
    SPLITS[task] = []
    if RUN_A:
        for s in SEEDS:
            tr, te = holdout_split(df, s); SPLITS[task].append(('A', s, te))
            ctx = Ctx(df.iloc[tr], df.iloc[te], labels, T['per_class'], s)
            run_jobs(f'{WORK}/{task}_A_seed{s}.jsonl', split_jobs(ctx, IN_METHODS), labels, f'{task} A seed{s}')
    if RUN_B:
        skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=0)
        for fold, (tr, te) in enumerate(skf.split(df, df['label'])):
            SPLITS[task].append(('B', fold, te))
            ctx = Ctx(df.iloc[tr], df.iloc[te], labels, T['per_class'], 1000 + fold)
            run_jobs(f'{WORK}/{task}_B_fold{fold}.jsonl', split_jobs(ctx, IN_METHODS), labels, f'{task} B fold{fold}')
print("✅ Part A + B complete")
""", 'gpu')

md(r"""
## 8. Part C: Cross-dataset PROMISE → NFR-SO + SBD ⏳
1. LLM zero-shot se 3,000 **unlabeled** NFR-SO sawal label karta hai
2. Har class ke 20 sabse confident = **bank**
3. Test (14,434) par: zero-shot, PROMISE ke examples (SRC-SIM-BAL), bank top-7 (SBD-TOP7), aur **SBD**
""")
code(r"""
if RUN_C:
    pool_df = x_pool.copy(); pool_df.index = range(len(pool_df))
    jp = [('ZS', g, 'p', build_prompt(pool_df.at[g, 'text'], X_LABELS, [])) for g in pool_df.index]
    dp = run_jobs(f'{WORK}/X_pool_ZS.jsonl', jp, X_LABELS, 'Cross pool ZS')
    P = np.array([dp[('ZS', g, 'p')]['p'] for g in pool_df.index])
    pool_df['pseudo'] = [X_LABELS[i] for i in P.argmax(1)]; pool_df['conf'] = P.max(1)
    bank = (pool_df.sort_values('conf', ascending=False).groupby('pseudo').head(BANK_PER_CLASS)
            .reset_index(drop=True))
    print("Bank:", bank['pseudo'].value_counts().to_dict(),
          "| pseudo-label accuracy (diagnostic):", round(float((bank['pseudo'] == bank['label']).mean()), 3))
    bank_ex = bank[['text', 'pseudo']].rename(columns={'pseudo': 'label'})

    run_jobs(f'{WORK}/X_test_ZS.jsonl',
             [('ZS', g, 'p', build_prompt(x_test.at[g, 'text'], X_LABELS, [])) for g in x_test.index],
             X_LABELS, 'Cross test ZS')
    ctx_src = Ctx(x_src, x_test, X_LABELS, 1, 0)
    run_jobs(f'{WORK}/X_test_SRC.jsonl', split_jobs(ctx_src, ['SRC-SIM-BAL']), X_LABELS, 'Cross SRC-SIM-BAL')
    ctx_bank = Ctx(bank_ex, x_test, X_LABELS, 1, 0)
    run_jobs(f'{WORK}/X_test_SBD.jsonl', split_jobs(ctx_bank, ['SBD', 'SBD-TOP7']), X_LABELS, 'Cross SBD')
    print("✅ Part C complete")
""", 'gpu')

md("## 9. Part D: Results, statistics, figures")
code(r"""
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from scipy.stats import binomtest
import matplotlib.pyplot as plt

def mf1(y, p, labels): return f1_score(y, p, labels=labels, average='macro', zero_division=0)

def preds_from(recs, m, gs, labels, calib=False, cf=None):
    out = []
    for g in gs:
        p = np.array(recs[(m, int(g), 'p')]['p'])
        if calib:
            c = np.array(cf(g)); p = p / np.clip(c, 1e-9, None); p = p / p.sum()
        out.append(labels[int(p.argmax())])
    return out

def mcnemar(y, a, b):
    y, a, b = map(np.array, (y, a, b)); ca, cb = a == y, b == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0

def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj

def boot_ci(y, p, labels, B=1000, seed=0):
    y, p = np.array(y), np.array(p); rng = np.random.RandomState(seed)
    s = [mf1(y[b], p[b], labels) for b in (rng.randint(0, len(y), len(y)) for _ in range(B))]
    return np.percentile(s, 2.5), np.percentile(s, 97.5)

ALL_METHODS = ['ZS'] + IN_METHODS
VARIANTS = ALL_METHODS + [m + '+CC' for m in ['ZS'] + CALIB]
REPORTED = {'FR-NFR': {'ZS': 0.67, 'RAND1': 0.40, 'RAND3': 0.53, 'RAND5': 0.61},
            'MC-NFR': {'ZS': 0.68, 'RAND1': 0.75, 'RAND3': 0.76, 'RAND5': 0.80}}

def get_preds(task, labels, part, sid, gs):
    zs = _load_done(f'{WORK}/{task}_ZS.jsonl')
    fn = f'{WORK}/{task}_{part}_' + ('seed' if part == 'A' else 'fold') + f'{sid}.jsonl'
    rs = _load_done(fn); rs.update({k: v for k, v in zs.items() if k[0] == 'ZS'})
    zcf = zs[('ZS', -1, 'cf')]['p']
    out, ntok = {}, {}
    for v in VARIANTS:
        base = v.replace('+CC', '')
        cf = (lambda g: zcf) if base == 'ZS' else (lambda g, b=base: rs[(b, int(g), 'cf')]['p'])
        out[v] = preds_from(rs, base, gs, labels, calib=v.endswith('+CC'), cf=cf)
        ntok[v] = np.mean([rs[(base, int(g), 'p')]['n'] for g in gs])
    return out, ntok

tableA, tableB, perclass, pt = [], [], {}, []
CVPRED = {}
for task, T in TASKS.items():
    df, labels = T['df'], T['labels']
    # ---- Part A: mean ± std over seeds (base-paper protocol)
    accA = {v: [] for v in VARIANTS}
    for part, sid, te in SPLITS[task]:
        if part != 'A': continue
        gs = df.index[te]; pr, nt = get_preds(task, labels, 'A', sid, gs)
        for v in VARIANTS: accA[v].append(mf1(df.loc[gs, 'label'], pr[v], labels))
        if sid == SEEDS[0]:
            for v in VARIANTS: pt.append({'task': task, 'method': v, 'avg_prompt_tokens': round(nt[v])})
    for v in VARIANTS:
        if accA[v]:
            tableA.append({'task': task, 'method': v, 'macro_f1_mean': round(np.mean(accA[v]), 4),
                           'macro_f1_std': round(np.std(accA[v]), 4), 'n_seeds': len(accA[v]),
                           'base_paper_reported': REPORTED[task].get(v, '')})
    # ---- Part B: 10-fold CV, every item once
    allp = {v: pd.Series(dtype=object) for v in VARIANTS}
    for part, sid, te in SPLITS[task]:
        if part != 'B': continue
        gs = df.index[te]; pr, _ = get_preds(task, labels, 'B', sid, gs)
        for v in VARIANTS: allp[v] = pd.concat([allp[v], pd.Series(pr[v], index=gs)])
    if len(allp['ZS']):
        y = df.loc[allp['ZS'].index, 'label'].values
        P = {v: allp[v].loc[allp['ZS'].index].values for v in VARIANTS}; CVPRED[task] = (y, P)
        comps = [(v, ref) for v in VARIANTS if v not in ('ZS',) for ref in ('ZS', 'RAND5')
                 if v != ref and not (v == 'RAND5+CC' and ref == 'RAND5')]
        raw = np.array([mcnemar(y, P[a], P[b]) for a, b in comps]); adj = holm(raw)
        pmap = {c: (r, a) for c, r, a in zip(comps, raw, adj)}
        for v in VARIANTS:
            lo, hi = boot_ci(y, P[v], labels)
            row = {'task': task, 'method': v, 'n': len(y), 'macro_f1': round(mf1(y, P[v], labels), 4),
                   'ci95': f'[{lo:.3f}, {hi:.3f}]', 'accuracy': round(accuracy_score(y, P[v]), 4)}
            for ref in ('ZS', 'RAND5'):
                if (v, ref) in pmap:
                    r, a = pmap[(v, ref)]; row[f'p_vs_{ref}'] = f'{r:.2e}'; row[f'p_vs_{ref}_holm'] = f'{a:.2e}'
            tableB.append(row)
        perclass[task] = pd.DataFrame({v: f1_score(y, P[v], labels=labels, average=None, zero_division=0).round(3)
                                       for v in VARIANTS}, index=labels)

tA, tB, tP = pd.DataFrame(tableA), pd.DataFrame(tableB), pd.DataFrame(pt)
tA.to_csv(f'{OUT}/A_holdout_5seeds.csv', index=False); tB.to_csv(f'{OUT}/B_cv10.csv', index=False)
tP.to_csv(f'{OUT}/prompt_length.csv', index=False)
for task, d in perclass.items(): d.to_csv(f'{OUT}/B_per_class_{task}.csv')
print("Part A (base-paper protocol, 5 seeds):"); display(tA)
print("Part B (10-fold CV, all items):"); display(tB)
""")
code(r"""
# Confusion matrices (MC-NFR, 10-fold CV)
if 'MC-NFR' in CVPRED:
    y, P = CVPRED['MC-NFR']; labels = TASKS['MC-NFR']['labels']; short = [l[:5] for l in labels]
    show = [v for v in ['ZS', 'RAND5', 'SIM-BAL', 'SIM-BAL+CC'] if v in P]
    fig, ax = plt.subplots(1, len(show), figsize=(6 * len(show), 5.5))
    for a, v in zip(np.atleast_1d(ax), show):
        cm = confusion_matrix(y, P[v], labels=labels); a.imshow(cm, cmap='Blues')
        a.set_xticks(range(len(labels))); a.set_xticklabels(short, rotation=60); a.set_yticks(range(len(labels)))
        a.set_yticklabels(short); a.set_title(f'{v} (macro-F1 {mf1(y, P[v], labels):.3f})')
        for r in range(len(labels)):
            for c in range(len(labels)):
                if cm[r, c]: a.text(c, r, cm[r, c], ha='center', va='center', fontsize=8,
                                    color='white' if cm[r, c] > cm.max() / 2 else 'black')
    plt.tight_layout(); plt.savefig(f'{OUT}/confusion_MC-NFR.png', dpi=200); plt.show()
""")
code(r"""
# Part C results
if RUN_C:
    yX = x_test['label'].values; gsX = x_test.index
    XP = {'ZS': preds_from(_load_done(f'{WORK}/X_test_ZS.jsonl'), 'ZS', gsX, X_LABELS)}
    rs = _load_done(f'{WORK}/X_test_SRC.jsonl'); XP['SRC-SIM-BAL'] = preds_from(rs, 'SRC-SIM-BAL', gsX, X_LABELS)
    rs = _load_done(f'{WORK}/X_test_SBD.jsonl')
    for m in ['SBD-TOP7', 'SBD']: XP[m] = preds_from(rs, m, gsX, X_LABELS)
    comps = [(m, 'ZS') for m in XP if m != 'ZS'] + [('SBD', 'SRC-SIM-BAL'), ('SBD', 'SBD-TOP7')]
    raw = np.array([mcnemar(yX, XP[a], XP[b]) for a, b in comps]); adj = holm(raw)
    rows = []
    for m in XP:
        lo, hi = boot_ci(yX, XP[m], X_LABELS, B=300)
        row = {'method': m, 'n': len(yX), 'macro_f1': round(mf1(yX, XP[m], X_LABELS), 4), 'ci95': f'[{lo:.3f}, {hi:.3f}]',
               'weighted_f1': round(f1_score(yX, XP[m], labels=X_LABELS, average='weighted', zero_division=0), 4),
               'accuracy': round(accuracy_score(yX, XP[m]), 4)}
        rows.append(row)
    tC = pd.DataFrame(rows)
    tCp = pd.DataFrame([{'comparison': f'{a} vs {b}', 'p': f'{r:.2e}', 'p_holm': f'{q:.2e}'}
                        for (a, b), r, q in zip(comps, raw, adj)])
    pcC = pd.DataFrame({m: f1_score(yX, XP[m], labels=X_LABELS, average=None, zero_division=0).round(3) for m in XP},
                       index=X_LABELS)
    pcC['support'] = pd.Series(yX).value_counts().reindex(X_LABELS).values
    tC.to_csv(f'{OUT}/C_cross.csv', index=False); tCp.to_csv(f'{OUT}/C_cross_tests.csv', index=False)
    pcC.to_csv(f'{OUT}/C_cross_per_class.csv'); bank.to_csv(f'{OUT}/C_bank.csv', index=False)
    display(tC); display(tCp); display(pcC)
""")
code(r"""
with open(f'{OUT}/run_info.json', 'w') as f:
    json.dump({'model': USED_MODEL, 'embedding': EMB_ID, 'seeds': SEEDS, 'cv_folds': CV_FOLDS,
               'bank_per_class': BANK_PER_CLASS, 'methods': IN_METHODS, 'calibrated': CALIB}, f, indent=1)
zpath = '/content/topic1_results.zip'
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for fn in glob.glob(f'{OUT}/*'): z.write(fn, 'results/' + os.path.basename(fn))
    for fn in glob.glob(f'{WORK}/*.jsonl'): z.write(fn, 'predictions/' + os.path.basename(fn))
print("Zip ready:", zpath, round(os.path.getsize(zpath) / 1e6, 1), "MB")
""")
code(r"""
from google.colab import files
files.download('/content/topic1_results.zip')
""", 'colab')
md(r"""
## ✅ Ho gaya!
`topic1_results.zip` download ho gayi hai (Drive ke `research_paper/topic1_llama` folder mein bhi sab save hai). **Ye zip Claude ko bhej dein.**
""")

nb = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
      'metadata': {'accelerator': 'GPU', 'colab': {'provenance': []},
                   'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}}
json.dump(nb, open(sys.argv[1], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('written', len(cells), 'cells')
