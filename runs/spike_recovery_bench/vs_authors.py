"""(1) Same added spikes, same pulses: ours vs the authors' algorithm (both see all pulses at once).
(2) Real cell 18, pulse by pulse, against the authors' labels (a reference, not the truth), all 29 currents."""
import paths
import sys,json; 
import numpy as np, spike_bench as b
from scipy.io import loadmat
from scipy.stats import wilcoxon
amps=np.ravel(loadmat(paths.MENA,variable_names=['listAmps'])['listAmps'])
out={}
for kind,names in (('own',['own0','own1','own2']),('near',[f'near{c}' for c in range(24)])):
    A=np.zeros((24,22,5));O=A.copy();Q=A.copy();ea=[];eo=[]
    for nm in names:
        X=loadmat(f'inj/{nm}.mat',variable_names=['TracesAll'])['TracesAll'];z=np.load(f'inj/{nm}_truth.npz');S=loadmat(f'inj/{nm}_auth.mat')['S']
        for s,t in zip(z['slots'],z['tm']):
            c=s if kind=='own' else int(nm[4:]); el=b.pick(t); sh=b.Shape(t[el]); tr=int(t[el[0]].argmin())
            cal=[X[j][:z['nt'][j]][:,el] for j in range(22)]
            ar=b.artifacts(cal,amps,sh)
            for j in range(22):
                n=z['nt'][j]; f,tt=z['truth'][s,j,:n],z['tt'][s,j,:n]
                k,e=b.score(S[s,j,:n]>1,S[s,j,:n]+tr-12,f,tt);A[c,j]+=k;ea+=e.tolist()
                g,ts,_=sh.matched(cal[j]-ar[j]);k,e=b.score(g,ts,f,tt);O[c,j]+=k;eo+=e.tolist()
                g,ts,_=sh.matched(cal[j]-cal[j].mean(0));Q[c,j]+=b.score(g,ts,f,tt)[0]
    fa,fo,fq=[b.f1(z.sum(1)) for z in(A,O,Q)]
    out[kind]={n:dict(F1=float(b.f1(k.sum((0,1)))),precision=float(k[...,0].sum()/(k[...,0]+k[...,1]).sum()),recall=float(k[...,0].sum()/(k[...,0]+k[...,2]).sum()),false_per_quiet_pulse=float(k[...,4].sum()/k[...,3].sum()),spikes=int((k[...,0]+k[...,2]).sum()),F1_per_cell=b.f1(k.sum(1)).round(3).tolist()) for n,k in(('authors',A),('ours',O),('template_subtraction+mf',Q))}
    out[kind]['timing_ms_median_p95']={'authors':np.percentile(ea,[50,95]).round(3).tolist(),'ours':np.percentile(eo,[50,95]).round(3).tolist()}
    d=fo-fa; out[kind]['ours_minus_authors']=dict(median=float(np.median(d)),better=int((d>0).sum()),worse=int((d<0).sum()),p=float(wilcoxon(d).pvalue) if (d!=0).any() else 1.)
    np.savez(f'out/auth_{kind}.npz',A=A,O=O,Q=Q)
S=loadmat('authors_real.mat')['S'][17]; TR=np.load('TR.npy').astype(float);t=np.load('T.npy')[17].astype(float)
el=b.pick(t);sh=b.Shape(t[el]);tr=int(t[el[0]].argmin());X=[TR[j][:,el] for j in range(29)]
def cell18(cal_n,scale=True,rep=1,kind='ours'):
    K=np.zeros((29,5));E=[]
    for r in range(rep):
        rng=np.random.default_rng(r);pm=[rng.permutation(51) for _ in range(29)]
        cal=[X[j][pm[j][:cal_n]] for j in range(29)]
        ar=b.artifacts(cal,amps,sh,scale) if kind=='ours' else [c.mean(0) for c in cal]
        for j in range(29):
            te=pm[j][cal_n:] if cal_n<51 else pm[j]
            g,ts,_=(sh.halfheight if kind=='half' else sh.matched)(X[j][te]-ar[j]);k,e=b.score(g,ts,S[j,te]>1,S[j,te]+tr-12);K[j]+=k;E+=e.tolist()
    return K,E
out['cell18']={}
for lab,a in dict(all51=(51,),scaled10=(10,True,20),carry10=(10,False,20),scaled5=(5,True,20),carry5=(5,False,20),tmpl_mf10=(10,True,20,'mean'),tmpl_half10=(10,True,20,'half')).items():
    K,E=cell18(*a);T=K.sum(0);out['cell18'][lab]=dict(F1=float(b.f1(T)),precision=float(T[0]/(T[0]+T[1])),recall=float(T[0]/(T[0]+T[2])),false_per_quiet=float(T[4]/T[3]),timing_med_p95=np.percentile(E,[50,95]).tolist(),F1_by_current={f'{amps[j]:.2f}':round(float(b.f1(K[j])),3) for j in range(15,29)})
json.dump(out,open('out/vs_authors.json','w'),indent=1);print(json.dumps(out,indent=0)[:6500])
