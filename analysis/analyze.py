import sys, json, os; sys.path.insert(0,'.')
from load import *
from sklearn.metrics import f1_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split, LeaveOneGroupOut
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.stats import binomtest
R=os.environ.get('PRED','../')
OUT={}
def boot(y,yp,L,B=1000,seed=0):
    rng=np.random.default_rng(seed); y=np.asarray(y); yp=np.asarray(yp); n=len(y); s=[]
    for _ in range(B):
        i=rng.integers(0,n,n); s.append(f1_score(y[i],yp[i],labels=L,average='macro',zero_division=0))
    return float(np.percentile(s,2.5)),float(np.percentile(s,97.5))
def mcn(y,a,b):
    ca,cb=np.asarray(a)==y,np.asarray(b)==y; n01,n10=int((ca&~cb).sum()),int((~ca&cb).sum())
    return binomtest(n10,n01+n10,.5).pvalue if n01+n10 else 1.0
def mf(y,yp,L): return f1_score(y,yp,labels=L,average='macro',zero_division=0)

# ---------- NFR-SO full test ----------
pool,test=nfrso(); y=test.label.values
a=agg([R+'predictions/topic1_results/X_test_ZS.jsonl',R+'predictions/topic1_results/X_test_SRC.jsonl',R+'predictions/topic1_results/X_test_SBD.jsonl',R+'predictions/phase2_results/X2_test.jsonl',R+'predictions/phase3_results/X_test_DEFZS.jsonl',R+'predictions/phase3_results/X_test_DEFSBDplus.jsonl'])
P={m:np.array([a[m][i] for i in range(len(test))]) for m in ['ZS','SRC-SIM-BAL','SBD','SBD-TOP7','SBD+','DEF-ZS','DEF-SBD+']}
P['ENS']=(P['SBD+']+P['DEF-SBD+'])/2
pred={m:np.array([XL[k] for k in p.argmax(1)]) for m,p in P.items()}
OUT['nfrso']={m:dict(f1=round(mf(y,yp,XL),4),ci=[round(v,3) for v in boot(y,yp,XL)]) for m,yp in pred.items()}
pc={}
for m in ['ZS','SRC-SIM-BAL','SBD','SBD+']:
    _,_,f,sup=precision_recall_fscore_support(y,pred[m],labels=XL,zero_division=0); pc[m]=dict(zip(XL,[round(v,3) for v in f]))
pc['support']=dict(zip(XL,[int(v) for v in sup])); OUT['nfrso_perclass']=pc
OUT['nfrso_cm_SBD+']=confusion_matrix(y,pred['SBD+'],labels=XL).tolist(); OUT['nfrso_cm_ZS']=confusion_matrix(y,pred['ZS'],labels=XL).tolist()

# ---------- XS ablation ----------
_,sub=train_test_split(np.arange(len(test)),test_size=3000,stratify=test['label'],random_state=7); sub=np.sort(sub)
ys=y[sub]
ab=agg(sorted(glob.glob(R+'predictions/phase3_results/X_abl_*.jsonl')))
abl={'ZS':pred['ZS'][sub],'SBD':pred['SBD'][sub],'SBD+':pred['SBD+'][sub]}
for m,dd in ab.items():
    g,yp=preds(dd,XL); assert list(g)==list(sub), m; abl[m]=np.array(yp)
OUT['ablation']={m:dict(f1=round(mf(ys,yp,XL),4),ci=[round(v,3) for v in boot(ys,yp,XL)]) for m,yp in abl.items()}

# ---------- MC-NFR per-class ----------
md=mc().reset_index(drop=True); ym=md.label.values
zs=agg([R+'predictions/topic1_results/MC-NFR_ZS.jsonl'])['ZS']
f1=agg(sorted(glob.glob(R+'predictions/topic1_results/MC-NFR_B_fold*.jsonl')))
f2=agg(sorted(glob.glob(R+'predictions/phase2_results/MC-NFR_B_fold*.jsonl')))
mcp={'ZS':preds(zs,MCL)[1],'DEF-ZS':preds(f2['DEF-ZS'],MCL)[1],'SIM5':preds(f1['SIM5'],MCL)[1],'RAND5':preds(f1['RAND5'],MCL)[1]}
OUT['mc_f1_check']={m:round(mf(ym,np.array(v),MCL),3) for m,v in mcp.items()}
pcm={}
for m,v in mcp.items():
    _,_,f,sup=precision_recall_fscore_support(ym,v,labels=MCL,zero_division=0); pcm[m]=dict(zip(MCL,[round(x,3) for x in f]))
pcm['support']=dict(zip(MCL,[int(x) for x in sup])); OUT['mc_perclass']=pcm
for m in ['ZS','DEF-ZS','SIM5']: OUT['mc_cm_'+m]=confusion_matrix(ym,mcp[m],labels=MCL).tolist()

# ---------- SVM in-domain (same folds) + LOPO ----------
def svm_cv(df,L,groups=None):
    yv=df.label.values; yp=np.empty(len(df),dtype=object)
    splitter=StratifiedKFold(10,shuffle=True,random_state=0).split(df,yv) if groups is None else LeaveOneGroupOut().split(df,yv,groups)
    for tr,te in splitter:
        v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True); X=v.fit_transform(df.text.values[tr])
        c=LinearSVC(C=1.0,class_weight='balanced',random_state=0).fit(X,yv[tr]); yp[te]=c.predict(v.transform(df.text.values[te]))
    return yp
fd=fr().reset_index(drop=True); sd=sec()
svm={}
for name,df,L in [('FR-NFR',fd,FRL),('MC-NFR',md,MCL),('Sec',sd,SECL)]:
    yp=svm_cv(df,L); svm[name]=dict(f1=round(mf(df.label.values,yp,L),4),ci=[round(v,3) for v in boot(df.label.values,yp,L)])
    svm[name+'_pred']=yp
OUT['svm_cv10']={k:v for k,v in svm.items() if not k.endswith('_pred')}
lopo={}
for name,df,L in [('FR-NFR',fd,FRL),('MC-NFR',md,MCL)]:
    yp=svm_cv(df,L,groups=df.ProjectID.values); lopo[name]=round(mf(df.label.values,yp,L),4)
OUT['svm_lopo']=lopo
# McNemar SVM vs best LLM configs (Llama)
fz=agg(sorted(glob.glob(R+'predictions/topic1_results/FR-NFR_B_fold*.jsonl')))
cmp={}
cmp['FR SVM vs SIM-BAL-TFIDF']=mcn(fd.label.values,svm['FR-NFR_pred'],preds(fz['SIM-BAL-TFIDF'],FRL)[1])
cmp['MC SVM vs SIM5']=mcn(ym,svm['MC-NFR_pred'],np.array(mcp['SIM5']))
s2=agg(sorted(glob.glob(R+'predictions/phase2_results/Sec_B_fold*.jsonl')))
cmp['Sec SVM vs SIM5']=mcn(sd.label.values,svm['Sec_pred'],preds(s2['SIM5'],SECL)[1])
OUT['svm_vs_llm_p_raw']={k:float('%.3g'%v) for k,v in cmp.items()}
# project counts
OUT['promise_projects']=int(fd.ProjectID.nunique())
json.dump(OUT,open('analysis.json','w'),indent=1)
print(json.dumps({k:v for k,v in OUT.items() if not k.startswith('mc_cm') and not k.startswith('nfrso_cm')},indent=1))
