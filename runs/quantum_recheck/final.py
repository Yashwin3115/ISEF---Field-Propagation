import paths,json,numpy as np,pickle
import silent as S
um=1e-6
th={'mono':1.309,'ring 7.5-10':1.742,'ring 15-20':1.397,'ring 30-36':1.308}
R=json.load(open('silent.json'));out={}
print('artifact / single-spike, each pad at its own threshold; magnetic = median, 0.2um misalignment')
for d in(5,10):
    for rho in(20,50,100,200):
        for k in th:
            q=R['%s|%d|%d'%(k,d,rho)];s=th[k]/R['thr'][k]
            out['%s|%d|%d'%(k,d,rho)]=dict(electric=q['electric']*s,mag={a:v*s for a,v in q['mag'].items()},single_sided=q['strip'] and q['strip']*s)
            print(d,rho,k,'E %.3g'%(q['electric']*s),'M',{a:'%.3g'%(v*s) for a,v in q['mag'].items()})
json.dump(dict(threshold_uA=th,ratios=out),open('silent_final.json','w'),indent=1)
# misalignment spread at rho=50,d=5 for ring 15-20
rng=np.random.default_rng(1);A=pickle.load(open('ap1.pkl','rb'))
b=[np.linalg.norm(S.Bstim(1.397*um,(15,20),np.array([[50*um,0,-5*um]]),.2,rng=rng))/34.81e-12 for _ in range(150)]
print('spread 5/50/95%',np.percentile(b,[5,50,95]))
# independent check of the null: ideal coax, ring vs full closed-circuit; feed removed = vertical coax
# saline tank: 100 uA, disk 8 mm, feed straight down vs coaxial ring return (r=30 mm)
mu=4e-7*np.pi
for r in(.02,.03,.045,.06):print('tank',r*1e3,'mm  B=%.3g nT'%(mu*100e-6/(2*np.pi*r)*1e9))
eta=150e-12
for r in(.03,.045):
    B=mu*1e-4/(2*np.pi*r);print('SNR in 60 s, 400us pulses at 100 Hz:',B*np.sqrt(60*.04)/eta,' offset 1 mm of ring vs disc leaves ~',B*1e-3/r*1e9,'nT')
