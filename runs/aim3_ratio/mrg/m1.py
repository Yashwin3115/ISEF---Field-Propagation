import sys; from mrg import *
job=sys.argv[1]; out=[]
f=Fiber(5.7,seg=3); c=f.nx[8]
if job=='check':
    # intracellular check: conduction speed of the published fiber
    f=Fiber(10.0,nn=21,seg=1); st=h.IClamp(f.nodes[0](.5)); st.delay=.1; st.dur=.1; st.amp=2
    a=h.Vector().record(f.nodes[5](.5)._ref_v); b=h.Vector().record(f.nodes[15](.5)._ref_v); h.finitialize(-80); h.continuerun(5)
    ta=np.argmax(np.array(a)>0)*h.dt; tb=np.argmax(np.array(b)>0)*h.dt; print('CV 10um fiber m/s',10*1.150/(tb-ta))
    for sg in (3,9):
        f=Fiber(5.7,seg=sg); c=f.nx[8]
        for sh in (0,250):
            m,p=fields(f.pos-c-sh,3.35,5.78); print('seg',sg,'shift',sh,'disk/point',f.thr(m,sq,.5),f.thr(p,sq,.5),flush=True)
else:
    a=float(job)
    for z in [v for v in (3.35,5,10,20,50,100,300,1000) if .03*a<=v]:
        for sh in (0,250):
            m,p=fields(f.pos-c-sh,z,a); P0=abs(p).max(); g=30/P0
            d,q=f.thr(m,sq,g),f.thr(p,sq,g); out.append(dict(a=a,z=z,shift=sh,disk_uA=d,point_uA=q,ratio=d/q)); print(out[-1],flush=True)
    json.dump(out,open(f'mrg_{job}.json','w'))
