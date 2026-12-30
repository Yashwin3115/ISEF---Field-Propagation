"""How soon can a spike be reported? The detector sees samples one by one and may use a spike position once a set share
of the spike's shape (its energy) has arrived. Artifact from 10 earlier pulses per current. (1) real cell 18, labels = authors';
(2) 24 shapes on the stimulating electrode with known added spikes, currents to 1.01 uA and to 1.51 uA. Then computing time."""
import paths
import sys,json,time; 
import numpy as np, spike_bench as b
from jump import *
SH=[.2,.3,.4,.5,.6,.7,.8,.9,.95]
def online(R,sh,share):
    n=len(R);W=sh.W.reshape(28,4,55);cE=np.cumsum((W**2).sum(1),1);full=cE[:,-1:]          # energy so far
    S=np.cumsum(np.einsum('net,let->nlt',R,W),2);ok=(cE>=share*sh.en.max())
    sz=np.where(ok,S/np.maximum(cE,1e-9),-9);hit=(sz>.5)
    best=np.where(hit,sz*np.sqrt(np.maximum(cE,1e-9)),-1)
    any_t=hit.any(1);f=any_t.any(1);t=any_t.argmax(1);l=best[np.arange(n),:,t].argmax(1)
    return f,b.LAGS[l]+sh.trough,t
def summ(K,D,Tm): return dict(F1=round(float(b.f1(K)),4),precision=round(float(K[0]/(K[0]+K[1])),4),recall=round(float(K[0]/(K[0]+K[2])),4),delay_after_trough_ms=(np.percentile(D,[50,95])*.05+.05).round(2).tolist(),report_time_ms=(np.percentile(Tm,[50,95])*.05+.05).round(2).tolist())
if __name__=='__main__':
    out={}
    t0=TM[17];el=b.pick(t0);sh=b.Shape(t0[el]);tr=int(t0[el[0]].argmin())
    for s in SH:
        K=np.zeros(5);D=[];Q=[]
        for rep in range(5):
            rng=np.random.default_rng(rep);pm=[rng.permutation(51) for _ in range(29)];ar=b.artifacts([TR[j][pm[j][:10]][:,el] for j in range(29)],amps,sh)
            for j in range(29):
                te=pm[j][10:];f=S[17,j,te]>1;tt=S[17,j,te]+tr-12;g,ts,t=online(TR[j][te][:,el]-ar[j],sh,s);K+=b.score(g,ts,f,tt)[0];ok=g&f;D+=(t[ok]-tt[ok]).tolist();Q+=t[ok].tolist()
        out[f'cell18 {s}']=summ(K,D,Q);print('cell18',s,out[f'cell18 {s}'])
    for nm,top in(('to1.01',18),('to1.51',22)):
      for s in SH:
        K=np.zeros(5);D=[];Q=[]
        for c in range(24):
            tpl=b.move(TM[c],P,403);e4=np.argsort(-np.abs(tpl).max(1))[:4];sh2=b.Shape(tpl[e4]);rng=np.random.default_rng([c,41]);X=[];fs=[];ts0=[];p=b.curve(rng,amps);lat=rng.uniform(9,22)
            for j in range(top):
                Y=TR[j][CL[j]][:,e4];Y=Y[rng.permutation(len(Y))].copy();f=rng.random(len(Y))<p[j];tt=lat+rng.normal(0,1,len(Y))
                for i in np.flatnonzero(f): Y[i]+=b.make_spike(tpl[e4],tt[i],rng.uniform(.7,1),1+.05*rng.normal())
                X.append(Y);fs.append(f);ts0.append(tt)
            ar=b.artifacts([x[:10] for x in X],amps,sh2)
            for j in range(top):
                g,l,t=online(X[j][10:]-ar[j],sh2,s);f,tt=fs[j][10:],ts0[j][10:];K+=b.score(g,l,f,tt)[0];ok=g&f&(abs(l-tt)<=10);D+=(t[ok]-tt[ok]).tolist();Q+=t[ok].tolist()
        out[f'onstim {nm} {s}']=summ(K,D,Q);print(nm,s,out[f'onstim {nm} {s}'])
    # computing time, one pulse at a time, one core
    shs=[b.Shape(TM[c][b.pick(TM[c])]) for c in range(24)];x=TR[22][0];eL=[b.pick(TM[c]) for c in range(24)];A=np.zeros((4,55))
    def timeit(f,n=20000):
        for _ in range(500): f()
        q=np.empty(n)
        for i in range(n): a=time.perf_counter_ns();f();q[i]=time.perf_counter_ns()-a
        return (np.percentile(q,[50,99,99.9])/1e3).round(1).tolist()
    s1=shs[17];x1=x[el][None];out['us_one_cell']=timeit(lambda:s1.matched(x1-A));BW=np.array([s.W/np.sqrt(s.en)[:,None] for s in shs]);EL=np.array(eL)
    A24=np.zeros((24,4,55))
    def all24():
        z=np.einsum('clk,ck->cl',BW,(x[EL]-A24).reshape(24,-1));return z.argmax(1)
    out['us_24_cells']=timeit(all24)
    import numba as nb
    W1=s1.W.reshape(28,4,55).transpose(2,0,1).copy()
    @nb.njit
    def step(acc,s,w):
        for l in range(28):
            for e in range(4): acc[l]+=s[e]*w[l,e]
        return acc.max()
    acc=np.zeros(28);sm=x[el][:,10].copy();step(acc,sm,W1[10]);out['us_one_new_sample_one_cell_incl_python_call']=timeit(lambda:step(acc,sm,W1[10]))
    print({k:v for k,v in out.items() if k.startswith('us_')},open('/proc/cpuinfo').read().split('model name')[1].split('\n')[0]);json.dump(out,open('out/closed_loop.json','w'),indent=1)
