import pandas as pd, numpy as np, json, glob, os
import os
DATA=os.environ.get('DATA','data/')
P=DATA+'promise_nfr.csv'
NAME={'A':'Availability','FT':'Fault tolerance','L':'Legal','LF':'Look and feel','MN':'Maintainability','O':'Operational','PE':'Performance','SC':'Scalability','SE':'Security','US':'Usability','PO':'Portability'}
def promise():
    d=pd.read_csv(P,sep=';')
    d['text']=d['RequirementText'].astype(str).str.strip()
    return d
def fr():
    d=promise().copy(); d['label']=np.where(d['class']=='F','Functional','Non-functional'); return d
def mc():
    d=promise(); d=d[~d['class'].isin(['F','PO'])].copy(); d['label']=d['class'].map(NAME); return d
def readj(f):
    return [json.loads(l) for l in open(f)]
SO=DATA+'so_nfr.csv'
SH=['A','PE','MN','PO','SC','SE','FT']
XL=[NAME[c] for c in SH]
def nfrso():
    n=pd.read_csv(SO,sep='!#!',engine='python'); n['text']=n['RequirementText'].astype(str).str.strip()
    names=['Availability','Performance','Maintainability','Portability','Scalability','Security','Fault Tolerance']
    n['ClassName']=n['class'].map(dict(enumerate(names))); n['number']=range(1,len(n)+1)
    so_map={'Availability':'Availability','Performance':'Performance','Maintainability':'Maintainability','Portability':'Portability','Scalability':'Scalability','Security':'Security','Fault Tolerance':'Fault tolerance'}
    n['label']=n['ClassName'].map(so_map)
    small=n.groupby('ClassName').sample(n=70,random_state=42)
    rest=n[~n['number'].isin(small['number'])].sample(n=3000,random_state=42)
    pool=rest[['text','label']].reset_index(drop=True)
    test=n[~n['number'].isin(set(rest['number']))][['text','label']].reset_index(drop=True)
    return pool,test
def agg(files):
    import collections
    out=collections.defaultdict(dict)
    for f in files:
        for r in readj(f):
            if 'p' in r: out[r['m']][r['g']]=r['p']
    return out
def preds(dd,L):
    g=sorted(i for i in dd if i>=0); return g,[L[int(np.argmax(dd[i]))] for i in g]
import re
SECDIR=DATA
def _read_txt(path):
    raw=open(path,'rb').read()
    for enc in ('utf-8-sig','utf-8','cp1252','latin-1'):
        try: return raw.decode(enc)
        except UnicodeDecodeError: pass
def sec():
    rows=[]
    for f in ['CPN.csv','GPS.csv','ePurse-selective.csv']:
        for line in _read_txt(SECDIR+f).splitlines():
            m=re.match(r'^\s*"?(.*?)"?\s*[;,\t]\s*"?(sec|nonsec|xyz)"?\s*[;,]*\s*$',line.strip(),flags=re.I)
            if m and len(m.group(1).split())>=2: rows.append((m.group(1).strip(),m.group(2).lower(),f))
    d=pd.DataFrame(rows,columns=['text','raw','src']); d=d[d.raw.isin(['sec','nonsec'])].reset_index(drop=True)
    d['label']=np.where(d.raw=='sec','Security','Non-security'); return d
FRL=['Functional','Non-functional']; MCL=[NAME[c] for c in ['A','FT','L','LF','MN','O','PE','SC','SE','US']]; SECL=['Security','Non-security']
QA=DATA
QA_NAME={'AVAILABILITY':'Availability','FAULT TOLERANCE':'Fault tolerance','MAINTAINABILITY':'Maintainability','PERFORMANCE':'Performance','SCALABILITY':'Scalability','SECURITY':'Security','USABILITY':'Usability'}
DL=['Availability','Fault tolerance','Maintainability','Performance','Scalability','Security','Usability']
def _norm(t,n=None):
    t=re.sub(r'\s+',' ',str(t)).strip(); return ' '.join(t.split()[:n]) if n else t
def newdom():
    p=promise()
    qa=pd.read_csv(QA+'quality_attributes.csv'); pure=qa[qa['source']!='PROMISE'].copy()
    pure['text']=pure['text'].map(_norm); pure['label']=pure['label'].map(QA_NAME)
    pure=pure[~pure['text'].str.lower().isin(set(p['text'].str.lower()))].drop_duplicates('text').reset_index(drop=True)
    iss=pd.read_csv(QA+'issues.csv'); iss['text']=iss['text'].map(lambda t:_norm(t,120)); iss['label']=iss['label'].map(QA_NAME)
    iss=iss[iss['text'].str.len()>0].reset_index(drop=True)
    return pure,iss
