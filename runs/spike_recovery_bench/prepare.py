"""Step 1: unpack Mena's data, make arrays, mark pulses where the authors' algorithm (step 0) finds no spike at all."""
import paths
import numpy as np
from scipy.io import loadmat
d = loadmat(paths.MENA)
np.save('TR.npy', d['TracesAll'].astype('f4')); np.save('T.npy', np.array(list(np.ravel(d['templates']))).astype('f4'))
np.save('positions.npy', loadmat('pos.mat')['P'].astype(float))
S = loadmat('authors_real.mat')['S']; cl = ~(S > 1).any(0); np.save('clean.npy', cl)
print('usable pulses per current', cl.sum(1))
