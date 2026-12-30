import json, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999','axes.labelcolor':'#191919','xtick.color':'#666','ytick.color':'#666','axes.titleweight':'bold','axes.titlelocation':'left'})
B,O,A,g='#257de0','#f47230','#00b894','#666666'; from pathlib import Path; out=str(Path(__file__).resolve().parents[2]/'figures/board/ratio')+'/'
R=json.load(open('rule.json')); M=[r for f in glob.glob('mrg/mrg_*.json') for r in json.load(open(f)) if r['shift']==0]
sm=[r for r in R if r['a']<6]; e=[r['a']/r['z']/np.arctan(r['a']/r['z'])/r['square']-1 for r in sm]; er=[r['a']/r['z']/np.arctan(r['a']/r['z'])/r['real']-1 for r in sm]; m2=[r['a']/r['z']/np.arctan(r['a']/r['z'])/r['ratio']-1 for r in M if r['a']<30]
print('small pads: square med/max',np.median(np.abs(e)),np.max(np.abs(e)),'chip pulse',np.median(np.abs(er)),np.max(np.abs(er)),'| myelinated a<=25',np.median(np.abs(m2)),np.max(np.abs(m2)))
f,ax=plt.subplots(figsize=(8.2,5.6),layout='constrained'); u=np.geomspace(.03,40,300)
ax.loglog(u,u/np.arctan(u),color='#191919',lw=2); ax.loglog(u,(1+u*u)**2,color=g,lw=2,ls='--')
for q,c,mk,l in (([(r['a']/r['z'],r['square']) for r in sm],B,'o','bare axon, pads 2 and 5.8 µm radius'),([(r['a']/r['z'],r['square']) for r in R if r['a']>6],O,'s','bare axon, wide pads 15 and 50 µm radius'),([(r['a']/r['z'],r['ratio']) for r in M if r['a']<30],A,'^','myelinated fiber, pads 5.8 and 25 µm radius')):
    ax.plot(*zip(*q),mk,ms=8,color=c,mec='white',mew=1.2,label=l,zorder=3)
ax.set(xlim=(.03,40),ylim=(.9,60),xlabel='pad radius ÷ height of the axon above the pad',ylabel='how many times too low the point formula is',title='Voltage, not curvature, sets the error over the pad')
ax.set_yticks([1,2,5,10,20,50],['1×','2×','5×','10×','20×','50×']); ax.set_xticks([.1,1,10],['0.1','1','10']); ax.minorticks_off()
ax.text(2.0,42,'curvature rule\n(1+a²/z²)²',color=g,ha='right'); ax.text(13,5.6,'voltage rule\n(a/z) ÷ arctan(a/z)',color='#191919'); ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,.72),fontsize=10.5); ax.grid(color='#eee',lw=.8)
f.text(.01,-.03,'Simulated. Metal disk pad, 0.2 ms negative current pulse.',color=g,fontsize=10); f.savefig(out+'R1_rule.png',dpi=200,bbox_inches='tight'); plt.close(f)
D=[r for k in range(3) for r in json.load(open(f'sw_{k}.json'))]; q=np.array([[a/b for a,b in zip(r['disk'],r['point'])] for r in D])
f,(a1,a2)=plt.subplots(1,2,figsize=(12.5,5),layout='constrained')
a1.hist(q[:,0],bins=np.arange(3,15,.5),color=B,ec='white',lw=2); med=np.median(q[:,0]); a1.axvline(med,color='#191919',lw=1.5); a1.text(med+.2,a1.get_ylim()[1]*.97,f'middle neuron {med:.1f}×',va='top')
a1.set(xlabel='how many times too low the point formula is',ylabel='number of simulated neurons',title='400 neurons, axon centered over the pad')
b=json.load(open('oat.json'))['base']; y=np.array(b['lat']); r=np.array(b['disk'])/np.array(b['point'])
lat=[0,2,5,10]; lo,mi,hi=np.percentile(q,[2.5,50,97.5],axis=0)
a2.axhline(1,color='#999',lw=1); a2.axvspan(0,6,color='#f1f1f1',zorder=0); a2.text(3.4,8.6,'over the pad',color=g,ha='center')
a2.plot(y[y<=20],r[y<=20],color=B,lw=2,label='main neuron'); a2.errorbar(lat,mi,[mi-lo,hi-mi],fmt='o',ms=8,color=O,mec='white',capsize=4,lw=2,label='400 neurons, middle 95%')
a2.set_yscale('log'); a2.set_yticks([.7,1,2,5,10],['0.7×','1×','2×','5×','10×']); a2.minorticks_off(); a2.set(ylim=(.6,12),xlabel='distance of the axon sideways from the pad center (µm)',ylabel='real pad ÷ point formula threshold',title='The error flips about 4 µm off center'); a2.legend(frameon=False,loc='upper right')
f.text(.01,-.04,'Simulated. Metal pad 8.75 × 12 µm, no electrode coating effect; including it lowers the main neuron from 4.7× to 3.9×.',color=g,fontsize=10); f.savefig(out+'R2_neurons.png',dpi=200,bbox_inches='tight'); plt.close(f)
E=[r for r in json.load(open('epi.json')) if r['frac']==.5 and not r['spont']]
f,ax=plt.subplots(figsize=(7.6,4),layout='constrained'); n=['typical channel' if r['name'][0]=='t' else r['name'] for r in E]
ax.barh(n[::-1],[r['disk0'] for r in E][::-1],color=[B]*(len(E)-1)+['#b8b8b8'],height=.55)
for i,r in enumerate(E[::-1]): ax.text(r['disk0']+1.5,i,f"{r['disk0']:.0f} mV   (point formula {r['ratio']:.1f}× too low)",va='center')
ax.set(xlim=(0,175),xlabel='voltage needed to fire the axon (mV)',title='Epilepsy channel changes make the axon easier to fire'); f.text(.01,-.05,'Simulated. Half the sodium channels carry the change. T767I is not shown: that axon fired by itself.',color=g,fontsize=10); f.savefig(out+'R3_epilepsy.png',dpi=200,bbox_inches='tight')
