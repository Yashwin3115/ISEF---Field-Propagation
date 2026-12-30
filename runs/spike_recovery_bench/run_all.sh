#!/bin/bash
# Everything, in order (about 15 min on 4 cores). Needs Octave, numba, and MENA_DIR / SOMECK_MAT set (see paths.py).
set -e
H="$(cd "$(dirname "$0")" && pwd)"; W="$H/../../results/runs/spike_recovery_bench"; mkdir -p "$W/inj" "$W/out"; W="$(cd "$W" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MENA_DIR="${MENA_DIR:-$H/../../data/mena_data}"
octave-cli -W "$H/authors.m" "$MENA_DIR/Data.mat" authors_real.mat > "$W/authors.log" 2>&1
python3 "$H/prepare.py"
python3 "$H/make_injected.py" own; seq 0 23 | xargs -P4 -I{} python3 "$H/make_injected.py" {}
(for r in 0 1 2; do echo own$r; done; seq 0 23 | sed 's/^/near/') | xargs -P4 -I{} sh -c "octave-cli -W '$H/authors.m' '$W/inj/{}.mat' inj/{}_auth.mat > '$W/inj/{}.log' 2>&1"
for k in own near onstim; do python3 "$H/bench.py" $k; done
for s in vs_authors jump nothing recover_map rule_check enlarge closed_loop brain_shapes same_footing joint_fit figures; do echo "== $s"; python3 "$H/$s.py"; done
