import paths
import json,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
s=json.load(open('scores.json'));a=s['1|0'];b=s['100|300'];v=lambda x:max(1,(5/x)**2)
q=[('Electrode (one pad)','ELECTRODE one pad'),('Diamond 2015, echo mode*',None),('Diamond 2024, 5 µm away','NV 2024 grade, pixel readout, gap 5um'),('SQUID, 250 µm loop','SQUID microscope 250um loop, 100um away'),('Diamond 2016, 5 µm away','NV 2016 grade, pixel readout, gap 5um'),('Atomic (OPM), best case','OPM best case (10 fT, 3mm cell, 1mm away, no bandwidth limit)'),('TMR 2026','TMR 2026 (68 pT @1kHz, 45x180um), 10um'),('Silicon carbide','SiC 2016, gap 5um'),('Boron nitride (hBN)','hBN foil 20nm (10 uT/rtHz per ~1um spot), gap 0.1um')]
x1=[15100 if k is None else v(a[k]) for _,k in q];x2=[562 if k is None else v(b[k]) for _,k in q]
f,(p,r)=plt.subplots(1,2,figsize=(14,5.6),gridspec_kw=dict(width_ratios=[1.25,1]))
y=range(len(q));p.hlines(y,x2,x1,color='#ccc',lw=2,zorder=1);p.scatter(x1,y,s=70,color='#5b2a86',label='One axon',zorder=2);p.scatter(x2,y,s=70,color='#e07b39',label='100 axons, 0.3 ms timing spread',zorder=2)
p.set_xscale('log');p.set_yticks(y,[n for n,_ in q]);p.invert_yaxis();p.set_xlabel('Stimuli to average for a clear signal (SNR 5), log scale');p.set_title('Noise: electrodes still win',loc='left',weight='bold');p.legend(frameon=False,loc='upper right');p.grid(axis='x',alpha=.25)
R=json.load(open('silent_final.json'))['ratios'];rh=[20,50,100,200]
for k,l,c in(('mono','normal pad','#999'),('ring 15-20','ring pad','#5b2a86')):
    e=[R[f'{k}|5|{h}']['electric'] for h in rh];m=[R[f'{k}|5|{h}']['mag']['0.2'] for h in rh]
    r.plot(rh,e,'--o',color=c,label=f'Electrode, {l}');r.plot(rh,m,'-o',color=c,label=f'Diamond (5 µm), {l}')
r.axhline(1,color='k',lw=.8);r.text(205,1.12,'artifact = spike',ha='right',fontsize=9);r.set_yscale('log');r.set_xlabel('Distance from the pad (µm)');r.set_ylabel('Pulse artifact ÷ one spike, log scale');r.set_title('Artifact: ring pad cancels it',loc='left',weight='bold');r.legend(frameon=False,loc='lower left',fontsize=9);r.grid(alpha=.25)
for z in(p,r):z.spines[['top','right']].set_visible(False)
f.text(.01,.005,'Simulated, exploratory. *Echo mode assumes a lab demo from 2015 can be read out in pixels next to cells. Ring pad has 0.2 µm random build error.',fontsize=9,color='#555')
f.tight_layout(rect=(0,.03,1,1));f.savefig('quantum_sensor_comparison.png',dpi=160)
