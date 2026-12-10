"""Generates Phase6_Review.ipynb: the experiments requested by the manuscript review.
Usage: python make_nb_p6.py out.ipynb   (data files are embedded, xz + base64)"""
import json, sys, lzma, base64, os

A = 'data/'  # folder with the public datasets (see README)
FILES = {'promise_nfr.csv': A + 'promise_nfr.csv',
         'CPN.csv': A + 'CPN.csv', 'GPS.csv': A + 'GPS.csv',
         'ePurse-selective.csv': A + 'ePurse-selective.csv', 'so_nfr.csv': A + 'so_nfr.csv',
         'quality_attributes.csv': A + 'quality_attributes.csv',
         'issues.csv': A + 'issues.csv'}
DATA = {k: base64.b64encode(lzma.compress(open(v, 'rb').read(), preset=9 | lzma.PRESET_EXTREME)).decode()
        for k, v in FILES.items()}

cells = []
def _src(s):
    L = s.strip('\n').split('\n'); return [l + '\n' for l in L[:-1]] + [L[-1]]
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': _src(s)})
def code(s): cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': _src(s)})

md(r"""
# Phase 6 — Review ke experiments
Ye notebook wo experiments chalata hai jo reviewer ne maange: **unseen projects**, **SBD+ ke repeated runs**, **doosra embedding model**, **Sec ke missing cells**, **BERT baseline**, **base paper ka OSF prompt**, aur (alag session mein) **bara model**.

**Kaggle par kaise chalayein:** Settings → Accelerator **GPU T4 x2** (ya P100), Internet **On** → *Run All*.
Har result `/kaggle/working/p6/` mein save hota hai. Session toot jaye to dobara *Run All* karein — jo ho chuka hai wo skip ho jayega (resume).
Aakhri cell `phase6_results.zip` banata hai — wo download karke mujhe bhej dein.

| Part | Kya | Andaza (T4) |
|---|---|---|
| A | Base paper ke apne prompts (OSF appendix): FR-NFR, MC-NFR, Sec | ~40 min |
| B | Unseen projects: RAND5, SIM5, SIM-BAL-TFIDF (PROMISE leave-one-project-out, SecReq leave-one-spec-out) | ~60 min |
| C | Sec ke missing cells (BAL-RAND, CC) | ~15 min |
| D | SBD/SBD+ repeated: NFR-SO 3 naye pools, PURE/Issues 3 repeats | ~3 ghante |
| E | Doosra embedding model (all-mpnet-base-v2): MC-NFR, FR-NFR, NFR-SO SBD+ | ~60 min |
| F | BERT-base fine-tuned (10-fold + unseen projects) | ~60 min |
| G | Bara model (Qwen2.5-14B, 4-bit) — **alag session mein**, `MODEL = 'qwen14'` | ~8–10 ghante |

Agar waqt kam ho to `PARTS` mein se kuch hata dein. Order of importance: **B, D, F, C, E, A, G**.
""")

code(r"""
# ======== SETTINGS ========
MODEL = 'llama'          # 'llama' (Parts A-F) ya 'qwen14' (Part G, alag session)
PARTS = __PARTS__   # Part G sirf MODEL='qwen14' par chalta hai
BATCH = 16
MOCK = False             # sirf testing: GPU ke baghair random scores
# ==========================
""")

code(r"""
import subprocess, sys
if not MOCK:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'sentence-transformers', 'bitsandbytes', 'accelerate'], check=False)
""")

code(r"""
import os, io, re, json, time, lzma, base64, zipfile, glob
import numpy as np, pandas as pd
WORK = '/kaggle/working/p6' if os.path.exists('/kaggle') else os.path.abspath('p6')
os.makedirs(WORK, exist_ok=True)
DATA = __DATA__
def _raw(name): return lzma.decompress(base64.b64decode(DATA[name]))
def _txt(name):
    raw = _raw(name)
    for enc in ('utf-8-sig', 'utf-8', 'cp1252', 'latin-1'):
        try: return raw.decode(enc)
        except UnicodeDecodeError: pass
print('WORK =', WORK)
""".replace('__DATA__', json.dumps(DATA)))

md("## 1. Data (wahi preprocessing jo pehle phases mein thi)")
code(r"""
NAME = {'A': 'Availability', 'FT': 'Fault tolerance', 'L': 'Legal', 'LF': 'Look and feel', 'MN': 'Maintainability',
        'O': 'Operational', 'PE': 'Performance', 'SC': 'Scalability', 'SE': 'Security', 'US': 'Usability', 'PO': 'Portability'}
promise = pd.read_csv(io.BytesIO(_raw('promise_nfr.csv')), sep=';')
promise['text'] = promise['RequirementText'].astype(str).str.strip()
FRL = ['Functional', 'Non-functional']
MCL = [NAME[c] for c in ['A', 'FT', 'L', 'LF', 'MN', 'O', 'PE', 'SC', 'SE', 'US']]
SECL = ['Security', 'Non-security']
fr = promise.copy(); fr['label'] = np.where(fr['class'] == 'F', 'Functional', 'Non-functional')
fr = fr[['text', 'label', 'ProjectID']].reset_index(drop=True)
mc = promise[~promise['class'].isin(['F', 'PO'])].copy(); mc['label'] = mc['class'].map(NAME)
mc = mc[['text', 'label', 'ProjectID']].reset_index(drop=True)

rows = []
for f in ['CPN.csv', 'GPS.csv', 'ePurse-selective.csv']:
    for line in _txt(f).splitlines():
        m = re.match(r'^\s*"?(.*?)"?\s*[;,\t]\s*"?(sec|nonsec|xyz)"?\s*[;,]*\s*$', line.strip(), flags=re.I)
        if m and len(m.group(1).split()) >= 2: rows.append((m.group(1).strip(), m.group(2).lower(), f))
sec = pd.DataFrame(rows, columns=['text', 'raw', 'ProjectID']); sec = sec[sec.raw.isin(['sec', 'nonsec'])].reset_index(drop=True)
sec['label'] = np.where(sec.raw == 'sec', 'Security', 'Non-security'); sec = sec[['text', 'label', 'ProjectID']]

TASKS = {'FR-NFR': dict(df=fr, labels=FRL, per_class=2), 'MC-NFR': dict(df=mc, labels=MCL, per_class=1),
         'Sec': dict(df=sec, labels=SECL, per_class=2)}
for t, T in TASKS.items(): print(t, len(T['df']), T['df']['label'].value_counts().to_dict())

# NFR-SO (same pool/test as before)
so = pd.read_csv(io.BytesIO(_raw('so_nfr.csv')), sep='!#!', engine='python')
so['text'] = so['RequirementText'].astype(str).str.strip()
names = ['Availability', 'Performance', 'Maintainability', 'Portability', 'Scalability', 'Security', 'Fault Tolerance']
so['ClassName'] = so['class'].map(dict(enumerate(names))); so['number'] = range(1, len(so) + 1)
so_map = {n: ('Fault tolerance' if n == 'Fault Tolerance' else n) for n in names}
so['label'] = so['ClassName'].map(so_map)
SH = ['A', 'PE', 'MN', 'PO', 'SC', 'SE', 'FT']; XL = [NAME[c] for c in SH]
small = so.groupby('ClassName').sample(n=70, random_state=42)
rest = so[~so['number'].isin(small['number'])].sample(n=3000, random_state=42)
x_pool0 = rest[['text', 'label']].reset_index(drop=True)
x_test = so[~so['number'].isin(set(rest['number']))][['text', 'label']].reset_index(drop=True)
from sklearn.model_selection import train_test_split
_, sub = train_test_split(np.arange(len(x_test)), test_size=3000, stratify=x_test['label'], random_state=7)
XS = x_test.iloc[np.sort(sub)]
x_src = promise[promise['class'].isin(SH)].copy(); x_src['label'] = x_src['class'].map(NAME)
x_src = x_src[['text', 'label']].reset_index(drop=True)
print('NFR-SO pool', len(x_pool0), 'test', len(x_test), 'XS', len(XS), '| source', len(x_src))

# PURE / Issues
QA_NAME = {'AVAILABILITY': 'Availability', 'FAULT TOLERANCE': 'Fault tolerance', 'MAINTAINABILITY': 'Maintainability',
           'PERFORMANCE': 'Performance', 'SCALABILITY': 'Scalability', 'SECURITY': 'Security', 'USABILITY': 'Usability'}
DL = ['Availability', 'Fault tolerance', 'Maintainability', 'Performance', 'Scalability', 'Security', 'Usability']
def _norm(t, n=None):
    t = re.sub(r'\s+', ' ', str(t)).strip(); return ' '.join(t.split()[:n]) if n else t
qa = pd.read_csv(io.BytesIO(_raw('quality_attributes.csv')))
pure = qa[qa['source'] != 'PROMISE'].copy(); pure['text'] = pure['text'].map(_norm); pure['label'] = pure['label'].map(QA_NAME)
pure = pure[~pure['text'].str.lower().isin(set(promise['text'].str.lower()))].drop_duplicates('text').reset_index(drop=True)
iss = pd.read_csv(io.BytesIO(_raw('issues.csv'))); iss['text'] = iss['text'].map(lambda t: _norm(t, 120))
iss['label'] = iss['label'].map(QA_NAME); iss = iss[iss['text'].str.len() > 0].reset_index(drop=True)
d_src = promise[promise['class'].isin(['A', 'FT', 'MN', 'PE', 'SC', 'SE', 'US'])].copy(); d_src['label'] = d_src['class'].map(NAME)
d_src = d_src[['text', 'label']].reset_index(drop=True)
DOMAINS = {'PURE': pure[['text', 'label']], 'Issues': iss[['text', 'label']]}
print('PURE', len(pure), '| Issues', len(iss), int(iss.label.notna().sum()))
""")

md("## 2. Prompts (bilkul pehle wale)")
code(r"""
DEFS = {'Availability': 'when and how reliably the system must be available to users (uptime)',
 'Fault tolerance': 'the ability to keep working or recover when failures or errors occur',
 'Legal': 'compliance with laws, regulations, standards, contracts or licences',
 'Look and feel': 'the appearance, style and visual design of the user interface',
 'Maintainability': 'how easily the system can be modified, updated, corrected or extended',
 'Operational': 'the operating environment, platforms and conditions in which the system must run',
 'Performance': 'speed, response time, throughput and capacity of the system',
 'Scalability': 'the ability to handle growth in users, data or workload',
 'Security': 'protection against unauthorised access, and protection of data and privacy',
 'Usability': 'how easy the system is to learn and use for its users',
 'Portability': 'the ease of moving or running the system on different platforms, devices, browsers or environments',
 'Functional': 'describes what the system should do: a function, behaviour, feature or service it must provide',
 'Non-functional': 'describes how well the system must work or a constraint on it: a quality such as performance, security, usability or reliability, or a legal or operational constraint',
 'Non-security': 'is not about security; it describes other functionality or quality aspects of the system'}
CF_TEXT = 'N/A'
def task_desc(labels):
    if len(labels) == 2:
        return (f"You will be provided with a requirement statement, and your task is to classify it as either "
                f"{labels[0]} or {labels[1]}. Return only the class label, with no additional text.")
    return ("You will be provided with a requirement statement, and your task is to classify it into one of the "
            "following classes: " + ", ".join(labels) + ". Return only the class label, with no additional text.")
def _assemble(d, text, examples):
    if not examples: return f"{d}\n\nRequirement: {text}\nClass →"
    ex = "\n".join(f"Requirement {j + 1}: {t}\nClass → {l}" for j, (t, l) in enumerate(examples))
    return f"{d}\nHere are some examples:\n{ex}\n\nNow classify: {text}\nClass →"
def build_prompt(text, labels, examples, mode=''):
    d = task_desc(labels)
    if mode == 'DEF': d = d + "\nClass definitions:\n" + "\n".join(f"- {l}: {DEFS[l]}" for l in labels)
    return _assemble(d, text, examples)
print(build_prompt('The system shall encrypt all passwords.', SECL, []))
""")

md("## 3. Model + scoring (wahi first-token / full-label scoring)")
code(r"""
import torch
MODEL_IDS = {'llama': 'unsloth/Llama-3.2-3B-Instruct', 'qwen14': 'Qwen/Qwen2.5-14B-Instruct'}
if not MOCK:
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    mid = MODEL_IDS[MODEL]
    tok = AutoTokenizer.from_pretrained(mid)
    if MODEL == 'qwen14':
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
        llm = AutoModelForCausalLM.from_pretrained(mid, quantization_config=q, device_map='auto')
    else:
        llm = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16, device_map='cuda')
    tok.padding_side = 'left'
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    llm.eval()
    def chat(p): return tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)
    def n_tokens(p): return len(tok(chat(p), add_special_tokens=False)['input_ids'])
    _LBL = {}
    def label_ids(labels):
        k = tuple(labels)
        if k not in _LBL:
            seqs = [tok.encode(l, add_special_tokens=False) for l in labels]; first = [s[0] for s in seqs]
            _LBL[k] = (first if len(set(first)) == len(first) else None, seqs)
        return _LBL[k]
    @torch.no_grad()
    def score(prompts, labels):
        first, seqs = label_ids(labels); texts = [chat(p) for p in prompts]
        if first is not None:
            enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(llm.device)
            lg = llm(**enc).logits[:, -1, :].float()
            return torch.softmax(lg[:, first], dim=-1).cpu().numpy()
        out = []
        for t in texts:
            base = tok.encode(t, add_special_tokens=False)
            rows = [base + s for s in seqs]; L = max(map(len, rows))
            ids = torch.full((len(rows), L), tok.pad_token_id); att = torch.zeros_like(ids)
            for r, b in enumerate(rows): ids[r, L - len(b):] = torch.tensor(b); att[r, L - len(b):] = 1
            lp = torch.log_softmax(llm(input_ids=ids.to(llm.device), attention_mask=att.to(llm.device)).logits.float(), -1)
            sc = np.array([sum(lp[r, p, ids[r, p + 1]].item() for p in range(L - len(s) - 1, L - 1)) for r, s in enumerate(seqs)])
            e = np.exp(sc - sc.max()); out.append(e / e.sum())
        return np.array(out)
else:
    _rng = np.random.default_rng(0)
    def n_tokens(p): return len(p.split())
    def score(prompts, labels): return _rng.dirichlet(np.ones(len(labels)), size=len(prompts))
print('model ready:', 'MOCK' if MOCK else MODEL_IDS[MODEL])
""")

code(r"""
_EMB = {}
def embedder(name='all-MiniLM-L6-v2'):
    if name not in _EMB:
        if MOCK:
            from sklearn.feature_extraction.text import HashingVectorizer
            hv = HashingVectorizer(n_features=256, alternate_sign=False, norm='l2')
            _EMB[name] = lambda texts: hv.transform(list(texts)).toarray()
        else:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer('sentence-transformers/' + name, device='cuda' if torch.cuda.is_available() else 'cpu')
            _EMB[name] = lambda texts, m=m: m.encode(list(texts), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return _EMB[name]
""")

md("## 4. Example selection + runner (resume)")
code(r"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
class Ctx:
    def __init__(self, pool, test, labels, per_class, seed, emb='all-MiniLM-L6-v2', exclude_same=False):
        self.pool, self.test, self.labels, self.m = pool.reset_index(drop=True), test, labels, per_class
        self.pos = {g: k for k, g in enumerate(test.index)}
        E = embedder(emb); self.S = E(test['text']) @ E(self.pool['text']).T
        if exclude_same:
            pt = self.pool['text'].values
            for r, g in enumerate(test.index): self.S[r, pt == test.at[g, 'text']] = -9.0
        tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english').fit(self.pool['text'])
        self.S_tf = cosine_similarity(tf.transform(test['text']), tf.transform(self.pool['text']))
        P = self.pool
        self.rand = {k: list(P.sample(n=min(k, len(P)), random_state=seed * 100 + k)[['text', 'label']].itertuples(index=False, name=None)) for k in (1, 3, 5)}
        bal = [tuple(P[P['label'] == l].sample(n=1, random_state=seed)[['text', 'label']].iloc[0]) for l in labels if (P['label'] == l).any()]
        rng = np.random.RandomState(seed); rng.shuffle(bal); self.bal = bal
    def _bal(self, row, m):
        ex = []
        for l in self.labels:
            idx = np.where(self.pool['label'].values == l)[0]
            for j in idx[np.argsort(-row[idx])][:m]: ex.append((row[j], self.pool.at[j, 'text'], l))
        return [(t, l) for _, t, l in sorted(ex, key=lambda x: x[0])]
    def _top(self, row, k):
        top = np.argsort(-row)[:k][::-1]
        return [(self.pool.at[j, 'text'], self.pool.at[j, 'label']) for j in top]
    def examples(self, method, g):
        r = self.pos[g]; base = method.split('+CC')[0]
        if base == 'ZS': return []
        if base.startswith('RAND'): return self.rand[int(base[4:])]
        if base == 'BAL-RAND': return self.bal
        if base in ('SIM3', 'SIM5'): return self._top(self.S[r], int(base[3:]))
        if base == 'SIM-BAL': return self._bal(self.S[r], self.m)
        if base == 'SIM-BAL-TFIDF': return self._bal(self.S_tf[r], self.m)
        if base in ('SBD', 'SBD+', 'BANKLABEL'): return self._bal(self.S[r], 1)
        raise ValueError(method)

def _load_done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try: d = json.loads(line); done[(d['m'], d['g'], d['k'])] = d
            except Exception: pass
    return done
def run_jobs(path, jobs, labels, tag):
    global BATCH
    done = _load_done(path); todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    if not todo: return done
    todo.sort(key=lambda j: len(j[3])); print(f'{tag}: {len(done)} saved, {len(todo)} baaki'); t0, k = time.time(), 0
    with open(path, 'a') as f:
        while k < len(todo):
            chunk = todo[k:k + BATCH]
            try: probs = score([j[3] for j in chunk], labels)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); BATCH = max(1, BATCH // 2); print('OOM -> BATCH', BATCH); continue
            for (m, g, kind, p), pr in zip(chunk, probs):
                rec = {'m': m, 'g': int(g), 'k': kind, 'p': [round(float(x), 6) for x in pr], 'n': n_tokens(p)}
                f.write(json.dumps(rec) + '\n'); done[(m, int(g), kind)] = rec
            f.flush(); k += len(chunk)
            if (k // BATCH) % 50 == 0 or k == len(todo):
                el = time.time() - t0; print(f'   {k}/{len(todo)} | {el/60:.1f} min | baqi ~{el/k*(len(todo)-k)/60:.0f} min')
    return done
def split_jobs(ctx, methods, mode=''):
    jobs = []
    for m in methods:
        for g in ctx.test.index:
            md_ = 'DEF' if m.startswith('DEF-') else mode
            mm = m[4:] if m.startswith('DEF-') else m
            ex = ctx.examples(mm, g)
            jobs.append((m, g, 'p', build_prompt(ctx.test.at[g, 'text'], ctx.labels, ex, md_)))
            if m.endswith('+CC'): jobs.append((m, g, 'cf', build_prompt(CF_TEXT, ctx.labels, ex, md_)))
    return jobs
def predictions(done, method, index, labels):
    P = np.array([done[(method, int(g), 'p')]['p'] for g in index])
    if method.endswith('+CC'):
        CF = np.array([done[(method, int(g), 'cf')]['p'] for g in index]); P = P / np.maximum(CF, 1e-9); P = P / P.sum(1, keepdims=True)
    return P
from sklearn.metrics import f1_score
SUMMARY = []
def record(part, setting, method, y, P, labels, extra=None):
    r = {'part': part, 'model': MODEL, 'setting': setting, 'method': method, 'n': len(y)}
    if len(y):
        yp = [labels[i] for i in np.asarray(P).argmax(1)]
        r['macro_f1'] = round(f1_score(y, yp, labels=labels, average='macro', zero_division=0), 4)
    if extra: r.update(extra)
    SUMMARY.append(r); pd.DataFrame(SUMMARY).to_csv(f'{WORK}/summary.csv', index=False); print(r)
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
def folds(df, kind):
    if kind == 'cv10': return list(StratifiedKFold(10, shuffle=True, random_state=0).split(df, df['label']))
    return list(LeaveOneGroupOut().split(df, df['label'], df['ProjectID']))
def run_split_eval(part, task, kind, methods, emb='all-MiniLM-L6-v2', tag=''):
    T = TASKS[task]; df, labels = T['df'], T['labels']; allP = {m: {} for m in methods}
    for i, (tr, te) in enumerate(folds(df, kind)):
        ctx = Ctx(df.iloc[tr], df.iloc[te], labels, T['per_class'], 1000 + i, emb=emb)
        d = run_jobs(f'{WORK}/{task}_{kind}{tag}_f{i}.jsonl', split_jobs(ctx, methods), labels, f'{part} {task} {kind}{tag} fold {i}')
        for m in methods:
            P = predictions(d, m, df.index[te], labels)
            for g, p in zip(df.index[te], P): allP[m][g] = p
    for m in methods:
        P = np.array([allP[m][g] for g in df.index]); record(part, f'{task} {kind}{tag}', m, df['label'].values, P, labels)
""")

md("## Part A — Base paper ke apne prompts (OSF appendix se, bilkul wahi wording)")
code(r"""
OSF = __OSF__
OSF_LABELS = {'FR-NFR': ['Functional', 'Non-functional'], 'Sec': ['Security', 'Non-security'],
              'MC-NFR': [{'Look and feel': 'Look and Feel', 'Fault tolerance': 'Fault Tolerance'}.get(l, l) for l in MCL]}
def osf_prompt(task, text, examples):
    disp = dict(zip(TASKS[task]['labels'], OSF_LABELS[task]))
    if not examples:
        return OSF[task]['zs_prefix'] + f"Requirement: {text}\nClass >>>"
    ex = ''.join(f"Requirement {j + 1}: {t}\nClass >>> {disp[l]}\n\n" for j, (t, l) in enumerate(examples))
    return OSF[task]['fs_prefix'] + ex + f"Now classify:\nRequirement: {text}\nClass >>>"
print(osf_prompt('MC-NFR', 'The system shall refresh the display every 60 seconds.', []))
if 'A' in PARTS and MODEL == 'llama':
    for task in ['MC-NFR', 'FR-NFR', 'Sec']:
        T = TASKS[task]; df, labels = T['df'], T['labels']; methods = ['ZS', 'RAND1', 'RAND3', 'RAND5']
        for kind in ['holdout', 'cv10']:
            if kind == 'holdout':
                splits = []
                for s_ in range(5):
                    idx, y = np.arange(len(df)), df['label'].values
                    trval, te = train_test_split(idx, test_size=0.1, stratify=y, random_state=s_)
                    tr, va = train_test_split(trval, test_size=1/9, stratify=y[trval], random_state=s_); splits.append((tr, te))
            else:
                splits = folds(df, 'cv10')
            per = {m: [] for m in methods}; allP = {m: {} for m in methods}
            for i, (tr, te) in enumerate(splits):
                ctx = Ctx(df.iloc[tr], df.iloc[te], labels, T['per_class'], i if kind == 'holdout' else 1000 + i)
                jobs = [(m, g, 'p', osf_prompt(task, df.at[g, 'text'], ctx.examples(m, g))) for m in methods for g in df.index[te]]
                d = run_jobs(f'{WORK}/OSF_{task}_{kind}_{i}.jsonl', jobs, OSF_LABELS[task], f'OSF {task} {kind} {i}')
                for m in methods:
                    P = predictions(d, m, df.index[te], labels)
                    per[m].append(f1_score(df['label'].values[te], [labels[k] for k in P.argmax(1)], labels=labels, average='macro', zero_division=0))
                    for g, p_ in zip(df.index[te], P): allP[m][g] = p_
            for m in methods:
                if kind == 'holdout':
                    record('A', f'{task} holdout OSF', m, [], None, labels, {'mean_f1': round(float(np.mean(per[m])), 4), 'sd': round(float(np.std(per[m])), 4)})
                else:
                    record('A', f'{task} cv10 OSF', m, df['label'].values, np.array([allP[m][g] for g in df.index]), labels)
""".replace('__OSF__', json.dumps(json.load(open('osf_templates.json')  # prompt templates from the base study's online appendix))))

md("## Part B — Unseen projects (leave-one-project-out)")
code(r"""
if 'B' in PARTS and MODEL == 'llama':
    for task in ['FR-NFR', 'MC-NFR', 'Sec']:
        run_split_eval('B', task, 'lopo', ['RAND5', 'SIM5', 'SIM-BAL-TFIDF'])
""")

md("## Part C — Sec ke missing cells")
code(r"""
if 'C' in PARTS and MODEL == 'llama':
    run_split_eval('C', 'Sec', 'cv10', ['BAL-RAND', 'ZS+CC', 'RAND5+CC', 'BAL-RAND+CC', 'SIM-BAL+CC'])
""")

md("## Part D — SBD / SBD+ repeated runs")
code(r"""
BANK_K = 20
def make_bank(df_, lab_col, conf_col, ok, labels, k):
    out = []
    for l in labels:
        c = df_[(df_[lab_col] == l) & ok].sort_values(conf_col, ascending=False).head(k)
        if len(c) < 3: c = df_[df_[lab_col] == l].sort_values(conf_col, ascending=False).head(k)
        out.append(c)
    return pd.concat(out).reset_index(drop=True)
def sbd_plus(tag, pool, test, labels, k, emb='all-MiniLM-L6-v2', exclude_test_self=False):
    # returns predictions dict for SBD and SBD+ on test, and bank purity
    pool = pool.copy(); pool.index = range(len(pool))
    d1 = run_jobs(f'{WORK}/{tag}_pool_ZS.jsonl', [('ZS', g, 'p', build_prompt(pool.at[g, 'text'], labels, [])) for g in pool.index], labels, f'{tag} pool ZS')
    REV = labels[::-1]
    d2 = run_jobs(f'{WORK}/{tag}_pool_ZSrev.jsonl', [('ZSrev', g, 'p', build_prompt(pool.at[g, 'text'], REV, [])) for g in pool.index], REV, f'{tag} pool ZS rev')
    P1 = np.array([d1[('ZS', g, 'p')]['p'] for g in pool.index]); P2 = np.array([d2[('ZSrev', g, 'p')]['p'] for g in pool.index])[:, ::-1]
    pool['l1'] = [labels[i] for i in P1.argmax(1)]; pool['l2'] = [labels[i] for i in P2.argmax(1)]
    pool['c1'] = P1.max(1); pool['c12'] = (P1.max(1) + P2[np.arange(len(P2)), P1.argmax(1)]) / 2; pool['agree'] = pool.l1 == pool.l2
    bank0 = pool.sort_values('c1', ascending=False).groupby('l1').head(k).reset_index(drop=True)
    bank1 = make_bank(pool, 'l1', 'c12', pool['agree'], labels, k)
    ctx2 = Ctx(bank1[['text', 'l1']].rename(columns={'l1': 'label'}), pool, labels, 1, 0, emb=emb, exclude_same=True)
    d3 = run_jobs(f'{WORK}/{tag}_pool_round2.jsonl', split_jobs(ctx2, ['BANKLABEL']), labels, f'{tag} pool round 2')
    P3 = np.array([d3[('BANKLABEL', g, 'p')]['p'] for g in pool.index])
    pool['l3'] = [labels[i] for i in P3.argmax(1)]; pool['c3'] = P3.max(1)
    bank2 = make_bank(pool, 'l3', 'c3', (pool.l3 == pool.l1) & pool['agree'], labels, k)
    pur = {}
    for nm, b, col in [('SBD', bank0, 'l1'), ('SBD+', bank2, 'l3')]:
        lab = b['label']; m = lab.notna(); pur[nm] = round(float((b.loc[m, col] == lab[m]).mean()), 3) if m.any() else None
    out = {}
    for nm, b, col in [('SBD', bank0, 'l1'), ('SBD+', bank2, 'l3')]:
        ctx = Ctx(b[['text', col]].rename(columns={col: 'label'}), test, labels, 1, 0, emb=emb, exclude_same=exclude_test_self)
        d = run_jobs(f'{WORK}/{tag}_test_{nm}.jsonl', split_jobs(ctx, [nm]), labels, f'{tag} test {nm}')
        out[nm] = predictions(d, nm, test.index, labels)
    return out, pur

if 'D' in PARTS and MODEL == 'llama':
    rest_pool = x_test.drop(index=XS.index)          # posts outside the 3,000-post test subset
    pools = {0: x_pool0}
    for s in (1, 2, 3): pools[s] = rest_pool.sample(n=3000, random_state=100 + s)[['text', 'label']]
    dz = run_jobs(f'{WORK}/XS_ZS.jsonl', [('ZS', g, 'p', build_prompt(XS.at[g, 'text'], XL, [])) for g in XS.index], XL, 'XS ZS')
    record('D', 'NFR-SO XS', 'ZS', XS['label'].values, predictions(dz, 'ZS', XS.index, XL), XL)
    for s, pl in pools.items():
        out, pur = sbd_plus(f'XS_pool{s}', pl, XS, XL, BANK_K)
        for nm, P in out.items(): record('D', f'NFR-SO XS pool{s}', nm, XS['label'].values, P, XL, {'bank_purity': pur[nm]})
    for dom, D in DOMAINS.items():
        test = D[D['label'].notna()]
        dzt = run_jobs(f'{WORK}/{dom}_ZS.jsonl', [('ZS', g, 'p', build_prompt(test.at[g, 'text'], DL, [])) for g in test.index], DL, f'{dom} ZS')
        record('D', dom, 'ZS', test['label'].values, predictions(dzt, 'ZS', test.index, DL), DL)
        for rep in (1, 2, 3):
            # SBD+ is deterministic up to GPU non-determinism: repeats measure run-to-run stability
            out, pur = sbd_plus(f'{dom}_rep{rep}', D, test, DL, 10, exclude_test_self=True)
            for nm, P in out.items(): record('D', f'{dom} rep{rep}', nm, test['label'].values, P, DL, {'bank_purity': pur[nm]})
""")

md("## Part E — Doosra embedding model (all-mpnet-base-v2)")
code(r"""
if 'E' in PARTS and MODEL == 'llama':
    run_split_eval('E', 'MC-NFR', 'cv10', ['SIM3', 'SIM5', 'SIM-BAL'], emb='all-mpnet-base-v2', tag='_mpnet')
    run_split_eval('E', 'FR-NFR', 'cv10', ['SIM5', 'SIM-BAL'], emb='all-mpnet-base-v2', tag='_mpnet')
    out, pur = sbd_plus('XS_pool0_mpnet', x_pool0, XS, XL, BANK_K, emb='all-mpnet-base-v2')
    for nm, P in out.items(): record('E', 'NFR-SO XS pool0 mpnet', nm, XS['label'].values, P, XL, {'bank_purity': pur[nm]})
""")

md("## Part F — BERT-base fine-tuned (10-fold + unseen projects)")
code(r"""
def bert_eval(task, kind, epochs=4, lr=2e-5, bs=16, maxlen=128):
    from transformers import AutoTokenizer as AT, AutoModelForSequenceClassification as AM
    T = TASKS[task]; df, labels = T['df'], T['labels']; lab2id = {l: i for i, l in enumerate(labels)}
    path = f'{WORK}/BERT_{task}_{kind}.json'
    done = json.load(open(path)) if os.path.exists(path) else {}
    btok = AT.from_pretrained('bert-base-uncased')
    for i, (tr, te) in enumerate(folds(df, kind)):
        if str(i) in done: continue
        torch.manual_seed(i)
        model = AM.from_pretrained('bert-base-uncased', num_labels=len(labels)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        Xtr = btok(list(df.text.values[tr]), truncation=True, max_length=maxlen, padding=True, return_tensors='pt')
        ytr = torch.tensor([lab2id[l] for l in df.label.values[tr]])
        model.train()
        for ep in range(epochs):
            perm = torch.randperm(len(tr))
            for b in range(0, len(tr), bs):
                ix = perm[b:b + bs]
                outb = model(input_ids=Xtr['input_ids'][ix].cuda(), attention_mask=Xtr['attention_mask'][ix].cuda(), labels=ytr[ix].cuda())
                outb.loss.backward(); opt.step(); opt.zero_grad()
        model.eval(); Xte = btok(list(df.text.values[te]), truncation=True, max_length=maxlen, padding=True, return_tensors='pt')
        with torch.no_grad():
            pr = torch.cat([torch.softmax(model(input_ids=Xte['input_ids'][b:b+64].cuda(), attention_mask=Xte['attention_mask'][b:b+64].cuda()).logits, -1).cpu() for b in range(0, len(te), 64)])
        done[str(i)] = {'g': [int(x) for x in df.index[te]], 'p': pr.numpy().round(6).tolist()}
        json.dump(done, open(path, 'w')); del model; torch.cuda.empty_cache()
    P = {}
    for v in done.values():
        for g, p in zip(v['g'], v['p']): P[g] = p
    record('F', f'{task} {kind}', 'BERT-base', df['label'].values, np.array([P[g] for g in df.index]), labels)
if 'F' in PARTS and MODEL == 'llama' and not MOCK:
    for task in ['FR-NFR', 'MC-NFR', 'Sec']:
        for kind in ['cv10', 'lopo']: bert_eval(task, kind)
""")

md("## Part G — Bara model (sirf MODEL = 'qwen14' par)")
code(r"""
if MODEL == 'qwen14':
    for task in ['FR-NFR', 'MC-NFR', 'Sec']:
        T = TASKS[task]; df, labels = T['df'], T['labels']
        dz = run_jobs(f'{WORK}/G_{task}_ZS.jsonl', [('ZS', g, 'p', build_prompt(df.at[g, 'text'], labels, [])) for g in df.index] +
                      [('DEF-ZS', g, 'p', build_prompt(df.at[g, 'text'], labels, [], 'DEF')) for g in df.index], labels, f'G {task} ZS/DEF')
        for m in ['ZS', 'DEF-ZS']: record('G', f'{task} cv10', m, df['label'].values, predictions(dz, m, df.index, labels), labels)
        run_split_eval('G', task, 'cv10', ['RAND5', 'SIM5'], tag='_g')
    dz = run_jobs(f'{WORK}/G_XS_ZS.jsonl', [('ZS', g, 'p', build_prompt(XS.at[g, 'text'], XL, [])) for g in XS.index], XL, 'G XS ZS')
    record('G', 'NFR-SO XS', 'ZS', XS['label'].values, predictions(dz, 'ZS', XS.index, XL), XL)
    out, pur = sbd_plus('G_XS_pool0', x_pool0, XS, XL, BANK_K)
    for nm, P in out.items(): record('G', 'NFR-SO XS pool0', nm, XS['label'].values, P, XL, {'bank_purity': pur[nm]})
""")

md("## Results zip (ye file mujhe bhejein)")
code(r"""
display(pd.DataFrame(SUMMARY)) if SUMMARY else print('no results yet')
zp = f'/kaggle/working/phase6_results_{MODEL}.zip' if os.path.exists('/kaggle') else f'phase6_results_{MODEL}.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f'{WORK}/*'): z.write(f, 'p6/' + os.path.basename(f))
print('saved', zp, round(os.path.getsize(zp) / 1e6, 1), 'MB')
""")

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
      'language_info': {'name': 'python'}, 'accelerator': 'GPU'}, 'nbformat': 4, 'nbformat_minor': 5}
txt = json.dumps(nb, indent=1).replace('__PARTS__', sys.argv[2] if len(sys.argv) > 2 else "['B', 'D', 'F', 'C', 'E', 'A']")
open(sys.argv[1], 'w').write(txt)
print('written', sys.argv[1], os.path.getsize(sys.argv[1]))
