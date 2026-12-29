import paths
import score as s,pickle
s.AP=pickle.load(open('ap1.pkl','rb'));um=1e-6
for N in(1,10,100):
    for sj in(0,3e-4) if N>1 else (0,):
        e=s.eV(.9e-12,8.5e5)
        print(N,sj,'echo50us',*['gap %g: %.3g vol'%(g,max(1,(5/s.ensemble(N,sj,g*um,2000*um,400*um,100*um,e,filt=s.hahn(50e-6)))**2)) for g in(1,5,10)],flush=True)
