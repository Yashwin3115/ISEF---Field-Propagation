"""F1: when recovery works. F2: scaling, brain shapes, speed. All spikes added to real recordings except where noted."""
import paths, json
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import spike_bench as b
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888', 'text.color': '#222', 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
BL, OR, GR = '#2a78d6', '#eb6834', '#4a3aa7'
F = paths.ROOT / 'figures' / 'board' / 'spike_recovery_bench'; F.mkdir(parents=True, exist_ok=True)
z = np.load('out/map.npz'); M = b.f1(z['M1'].sum((0, 1))); g = z['G']; ratio = z['RAT']; eps = z['EPS']
prod = np.median(.2 / (g[:, :, 2, 5] / (ratio[2] * eps[5]))); np.savetxt('out/allowed.txt', [prod])
f, (p, q) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
cm = LinearSegmentedColormap.from_list('b', ['#eef4fc', '#86b6ef', '#184f95'])
p.imshow(M, origin='lower', cmap=cm, vmin=.4, vmax=1, aspect='auto')
for i in range(8):
    for j in range(8): p.text(j, i, f'{M[i, j]:.2f}', ha='center', va='top' if abs(np.log10(eps[j] * ratio[i] / prod)) < .3 else 'center', fontsize=10, color='white' if M[i, j] > .8 else '#222', zorder=3) if abs(np.log10(eps[j] * ratio[i] / prod)) >= .3 else p.text(j + .22, i + .25, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=10, color='white', zorder=3)
lx = np.interp(np.log10(prod / ratio), np.log10(eps), range(8), left=np.nan, right=np.nan); p.plot(lx, range(8), color=OR, lw=2.5, zorder=1)
p.set_xticks(range(8), ['0.01', '0.03', '0.1', '0.3', '1', '3', '10', '30']); p.set_yticks(range(8), [f'{r:g}' for r in ratio]); p.set_xlabel('Artifact left after subtraction (% of the artifact)'); p.set_ylabel('Artifact ÷ spike'); p.set_title(f'Spike recovery score (F1). Orange line: error × ratio = {prod:.2f}')
M3 = b.f1(z['M3'].sum(0))[0]; T = z['LOST'] * .05
for k, c in ((1, BL), (4, OR), (7, GR)):
    q.plot(T, M3[:, k], '-o', color=c, lw=2, ms=6); la = z['LAT'][k] * .05; q.axvline(la, color=c, lw=1, ls=':'); q.text(la - .02, .5, f'spike at {la:.2f} ms', color='#222', fontsize=10.5, rotation=90, ha='right', va='center')
q.set_xlabel('Recording lost to a saturated amplifier (ms)'); q.set_ylabel('Recovery score (F1)'); q.set_ylim(0, 1.04); q.set_xlim(0, 1.75); q.grid(axis='y', alpha=.25); q.set_title('A saturated amplifier ends it')
f.text(.01, .005, 'Hybrid test: 24 real retina spike shapes, real noise and the real artifact shape at the stimulating electrode (Mena et al. 2017), enlarged. Firing chance 0.5; guessing "spike" every time scores 0.67.', fontsize=9.5, color='#555')
f.tight_layout(rect=(0, .035, 1, 1)); f.savefig(F / 'R1_when_recovery_works.png', dpi=160); plt.close()

J = json.load(open('out/joint.json')); C = json.load(open('out/closed_loop.json'))
f, ax = plt.subplots(1, 3, figsize=(16, 5.2))
for a, k, t in ((ax[0], 'retina', 'Retina spike shapes (24)'), (ax[1], 'brain', 'Mouse brain spike shapes (200)')):
    d = J[k][:6]; x = [r['ratio'] for r in d]
    for m, c, n, dy in (('scaled', BL, 'artifact scaled with current', .02), ('unscaled', OR, 'artifact not scaled', -.05)):
        y = [r[m] for r in d]; a.plot(x, y, '-o', color=c, lw=2, ms=7, label=n)
    a.set_xscale('log'); a.set_xticks([1, 3, 10, 30], ['1', '3', '10', '30']); a.minorticks_off(); a.set_ylim(0, 1.04); a.set_xlabel('Artifact ÷ spike'); a.set_title(t); a.grid(axis='y', alpha=.25); a.axhline(.67, color='#999', lw=1, ls='--')
ax[0].text(.9, .69, 'always guessing "spike"', fontsize=9.5, color='#555'); ax[0].legend(frameon=False, loc='lower left'); ax[0].set_ylabel('Recovery score (F1)')
S = ['0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '0.95']
for k, c, n, mk in (('cell18', BL, 'real spikes (one retina cell)', 's'), ('onstim to1.01', OR, 'added spikes, up to 1.01 µA', 'o'), ('onstim to1.51', GR, 'added spikes, up to 1.51 µA', '^')):
    ax[2].plot([C[f'{k} {s}']['delay_after_trough_ms'][0] for s in S], [C[f'{k} {s}']['F1'] for s in S], '-', marker=mk, color=c, lw=2, ms=7, label=n)
ax[2].set_ylim(0, 1.04); ax[2].set_xlabel('Reported this long after the spike\'s peak (ms)'); ax[2].set_title('How soon a spike can be reported'); ax[2].grid(axis='y', alpha=.25); ax[2].legend(frameon=False, loc='lower left')
f.text(.01, .005, 'Left, middle: known spikes added to real noise and real artifacts, artifact enlarged; artifact learned at one lower current. Right: replayed recordings, not a live device.', fontsize=9.5, color='#555')
f.tight_layout(rect=(0, .035, 1, 1)); f.savefig(F / 'R2_scaling_brain_and_speed.png', dpi=160)
