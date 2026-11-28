#!/bin/bash
#SBATCH -J gh-review-ret
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00
#SBATCH -o gh-review-ret-%j.log
# The two small comparisons behind the return round of the paper's second review, in ONE GH200
# job. Every inexor run uses nearest drift rounding (the validated configuration).
#
#   H  inexor at cgh64 (512^3, 256 Mpc/h), 40 steps, from two sets of device-generated ICs with
#      the same seed: an EH98 linear spectrum and the CAMB table of the 4096^3 runs. The two
#      cards, each over its own linear prediction, separate the linear spectrum from the code
#      version in the 8192^3 run's (EH98) excess over the 40-step 4096^3 run (CAMB).
#   I  DISCO-DJ from its own white noise, 2LPT and 3LPT ICs at z = 9 (exact growth), 120 steps,
#      ik, single precision on a 1024^3 mesh, stopped at the steps nearest z = 2, 1 and 0.5 (the
#      4096^3 run's snapshot steps 63 / 84 / 99) and at z = 0, for seeds 0 and 1: cards, so the
#      3LPT / 2LPT ratio is known at every epoch of the emulator comparison, with a second
#      realization for its scatter.
#
# Required: INEXOR_RUNS (run root), DISCO_SRC (DISCO-DJ project checkout), SAME_ICS (the v0.1.0
# same-ICs work dir, whose cgh64/ics give DISCO-DJ's a-grid and cosmology), PK_TABLE (the CAMB
# z = 0 table the 4096^3 ICs were made from). Optional: INEXOR_SRC (default the submission dir),
# REHEARSAL=1 (laptop: no env guards, every python leg echoed, inputs not checked). The account
# is passed with -A:
#   INEXOR_RUNS=$SCRATCH/inexor_runs DISCO_SRC=$HOME/src/disco-mocks \
#     SAME_ICS=$SCRATCH/inexor_runs/gh-same-ics-1068869 \
#     PK_TABLE=$SCRATCH/inexor_runs/c-hero-v010-camb-ics/linear_pk_camb.json \
#     sbatch -A <account> scripts/compare/gh_review_return_vista.sbatch
#
# Guards and the cdev8 smoke are fatal; every later leg records its rc and the job continues,
# a leg whose input is missing is reported and skipped, and the job exits 1 if any leg failed.
# Wall, estimated: guards ~10 min, smoke ~5, H ~20, I ~50 (16 evolves of <= 1 min, 16 cards of
# ~2 min): ~1.5 h; 3 h requested.

set -u
export PATH="$HOME/.pixi/bin:$PATH"
export PYTHONUNBUFFERED=1
export CONDA_OVERRIDE_CUDA=12.0
REH=${REHEARSAL:-0}
[ "$REH" = 1 ] || command -v pixi >/dev/null || { echo "FATAL: pixi not on PATH"; exit 1; }

INEXOR=${INEXOR_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}
DISCO=${DISCO_SRC:?set DISCO_SRC to the DISCO-DJ project checkout}
RUNS=${INEXOR_RUNS:?set INEXOR_RUNS to the run root}
SAME=${SAME_ICS:?set SAME_ICS to the v0.1.0 same-ICs work dir}
TABLE=${PK_TABLE:?set PK_TABLE to the CAMB linear P(k) table of the 4096^3 ICs}
[ -f "$INEXOR/src/inexor/engine.py" ] || { echo "FATAL: not an inexor checkout: $INEXOR"; exit 1; }
JOB=${SLURM_JOB_ID:-rehearsal}
WORK=$RUNS/gh-review-ret-$JOB
T=$WORK/trace
mkdir -p "$T"

# the allocator policy of the earlier review jobs, so timings and peaks compare
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
export XLA_CLIENT_MEM_FRACTION=0.95
export XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB=160
unset JAX_COMPILATION_CACHE_DIR JAX_PLATFORMS CUDA_VISIBLE_DEVICES XLA_PYTHON_CLIENT_MEM_FRACTION

K=120
LAYOUT="--slack 0.10 --alloc-margin 0.10 --arena-frac 0.01"
BIND="numactl --membind=0"
MEMBIND="--membind-nodes 0"
MT=scripts/compare/memtrace.py
DRV=scripts/compare/disco_crosscheck.py
DEV=scripts/run/device_run.py
PY=$INEXOR/.pixi/envs/gpu/bin/python3.14
. "$INEXOR/scripts/run/job_lib.sh"

echo "=== $(hostname) job $JOB $(date) ==="
git -C "$INEXOR" log --oneline -1
git -C "$DISCO" log --oneline -1
if [ "$REH" != 1 ]; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
  free -g | head -2
  numactl --hardware | head -6
fi
env | grep -E '^(XLA_|JAX_)' | sort

rc_total=0
leg () {  # fatal
  local name="$1"; shift
  echo ""; echo "=== LEG $name start $(date +%s) ($(date +%H:%M:%S)) ==="
  "$@"; local rc=$?
  echo "--- LEG $name rc=$rc end $(date +%s) ($(date +%H:%M:%S)) ---"
  [ $rc -eq 0 ] || { echo "FATAL: leg $name failed (rc=$rc)"; exit $rc; }
}
soft () {  # records rc and continues
  local name="$1"; shift
  echo ""; echo "=== LEG $name start $(date +%s) ($(date +%H:%M:%S)) ==="
  "$@"; local rc=$?
  echo "--- LEG $name rc=$rc end $(date +%s) ($(date +%H:%M:%S)) ---"
  [ $rc -eq 0 ] || rc_total=$((rc_total + 1))
  return 0
}
# need NAME FILE...: true if every FILE exists; otherwise reports the leg as skipped, counted
need () {
  local name=$1 f; shift
  [ "$REH" = 1 ] && return 0
  for f in "$@"; do
    [ -e "$f" ] || { echo ""; echo "=== SKIP $name: missing $f"; rc_total=$((rc_total + 1)); return 1; }
  done
}

if [ "$REH" = 1 ]; then
  ipy () { echo "  [rehearsal] ipy $*"; }
  icpu () { echo "  [rehearsal] icpu $*"; }
  dpy () { echo "  [rehearsal] dpy $*"; }
  PY=python3
else
  ipy () { (cd "$INEXOR" && $BIND pixi run --frozen -e gpu python "$@"); }
  icpu () { (cd "$INEXOR" && JAX_PLATFORMS=cpu $BIND pixi run --frozen -e gpu python "$@"); }
  dpy () { (cd "$INEXOR" && $BIND pixi run --frozen --manifest-path "$DISCO/pixi.toml" -e gpu python "$@"); }
fi

# ---- guards
clean_checkout () {
  git -C "$1" diff --quiet HEAD || { echo "FATAL: $1 has modified tracked files"; git -C "$1" status -s; return 1; }
  echo "$1 clean at $(git -C "$1" rev-parse --short HEAD)"
}
inputs_present () {
  local f bad=0
  for f in "$SAME/cgh64/ics/manifest.json" "$TABLE"; do
    [ -f "$f" ] || { echo "missing $f"; bad=1; }
  done
  return $bad
}
# fresh_disco_env: DISCO's gpu env is removed and reinstalled through a new, empty package cache
# on every job, then setup-gpu pip-installs jax[cuda12] and DISCO-DJ into it. A scratch purge
# can delete files from the env, from its pip-installed packages (which env_census cannot see)
# and from a shared package cache, without pixi noticing.
fresh_disco_env () {
  local cache
  cache=$SCRATCH/pixi-cache-disco-$JOB-$(date +%s)
  echo "disco env: rebuilding through the empty cache $cache"
  mkdir -p "$cache" || return 1
  (cd "$DISCO" && pixi clean -e gpu && PIXI_CACHE_DIR=$cache pixi install -e gpu) || return 1
  env_census "$DISCO/.pixi/envs/gpu" || return 1
  (cd "$DISCO" && pixi run -e gpu setup-gpu)
}
if [ "$REH" != 1 ]; then
  leg checkout-inexor clean_checkout "$INEXOR"
  leg checkout-disco clean_checkout "$DISCO"
  . "$INEXOR/scripts/run/gpu_env.sh"
  leg env-inexor ensure_gpu_env "$INEXOR"
  leg env-disco fresh_disco_env
  leg checkout-inexor-after-install clean_checkout "$INEXOR"
  leg gate-disco dpy -c "
import json, importlib.metadata as md, jax, discodj
url = json.loads(md.distribution('discodj').read_text('direct_url.json') or '{}')
commit = url.get('vcs_info', {}).get('commit_id', '')
print('discodj', md.version('discodj'), commit, discodj.__file__)
print('jax', jax.__version__, jax.devices())
assert jax.__version__ == '0.10.1', jax.__version__
assert commit.startswith('a687972'), commit
assert jax.devices()[0].platform == 'gpu', jax.devices()
"
  leg gate-inexor ipy -c "import jax, inexor; print('inexor', inexor.__file__, 'jax', jax.__version__, jax.devices()); assert jax.devices()[0].platform == 'gpu'"
  leg inputs inputs_present
fi

# ---- helpers
# inexor_ics TAG PRESET OUT [--pk-table FILE]: device-generated ICs at the default seed
inexor_ics () {
  local tag=$1 P=$2 OUT=$3; shift 3
  soft "$tag" ipy $MT --out "$T/$tag.jsonl" -- \
    scripts/run/realization.py ics --config "$P" --workdir "$OUT" --generator device "$@"
}
# inexor_run TAG PRESET ICS KSTEPS CARD_EXTRA: preflight, run, card into $WORK/TAG/{ckpt,prod};
# float64 fine tiles, nearest rounding; soft legs
inexor_run () {
  local tag=$1 P=$2 ICS=$3 KS=$4 mw=$5
  local W=$WORK/$tag
  local CKPT=$W/ckpt PROD=$W/prod R="--drift-rounding nearest" FD="--fine-dtype float64"
  mkdir -p "$W" "$PROD"
  need "$tag-run" "$ICS/manifest.json" || return 0
  soft "$tag-preflight" ipy $MT --out "$T/$tag-preflight.jsonl" -- \
    $DEV preflight --preset "$P" --workdir "$ICS" --cards 1 --card "$W/preflight.json" \
    --scratch "$RUNS" $MEMBIND $LAYOUT $FD $R
  soft "$tag-run" ipy $MT --out "$T/$tag-run.jsonl" -- \
    $DEV run --preset "$P" --workdir "$ICS" --cards 1 --card "$W/run.json" --k-steps "$KS" \
    --stop-at "$KS" --timed-last $MEMBIND --beat 60 $LAYOUT $FD $R \
    --checkpoint-dir "$CKPT" --checkpoint-every "$KS"
  ln -sfn "$CKPT" "$PROD/ckpt"
  need "$tag-card" "$CKPT/gen0/manifest.json" && \
    soft "$tag-card" icpu scripts/run/realization.py card --config "$P" --workdir "$PROD" \
      --k-steps "$KS" $LAYOUT $FD $R --heartbeat 60 --tile-workers 8 --card-pool $mw
}
# disco_export PRESET ICS KSTEPS OUT SNAPSHOT_Z
disco_export () {
  soft "disco-export-$1-k$3" icpu $DRV export --config "$1" --ic-dir "$2" --k-steps "$3" \
    --snapshot-z "$5" --out "$4"
}
# disco_own NAME GRID SEED ORDER NMESH OUT [STOP_Z]: DISCO-DJ from its own nLPT ICs, ik, single
disco_own () {
  local stop=(); [ -n "${7:-}" ] && stop=(--stop-z "$7")
  need "$1" "$2" && soft "$1" dpy $MT --out "$T/$1.jsonl" -- \
    $DRV evolve-own --grid-from "$2" --seed "$3" --lpt-order "$4" --n-mesh "$5" \
    --precision single ${stop[@]+"${stop[@]}"} --out "$6"
}
# disco_card NAME NPZ PRESET KSTEPS WORKDIR [CARD_EXTRA]
disco_card () {
  need "$1" "$2" && soft "$1" icpu $DRV card --in "$2" -- --config "$3" --k-steps "$4" \
    --workdir "$5" --coarse-match-order 3 $LAYOUT ${6:-}
}

# ---- smoke (fatal): every leg type at cdev8, 20 steps
SK=20
S=$WORK/smoke
mkdir -p "$S"
smoke_ok () { [ "$REH" = 1 ] || [ $rc_total -eq 0 ]; }
inexor_ics smoke-ics-eh cdev8 "$S/ics-eh"
inexor_ics smoke-ics-camb cdev8 "$S/ics-camb" --pk-table "$TABLE"
inexor_run smoke-eh cdev8 "$S/ics-eh" $SK "--min-weight 1"
inexor_run smoke-camb cdev8 "$S/ics-camb" $SK "--min-weight 1"
disco_export cdev8 "$S/ics-eh" $SK "$S/disco_in.npz" 1
disco_own smoke-own2-z1 "$S/disco_in.npz" 0 2 256 "$S/own2-z1.npz" 1
disco_own smoke-own3 "$S/disco_in.npz" 0 3 256 "$S/own3.npz"
disco_card smoke-own2-z1-card "$S/own2-z1.npz" cdev8 $SK "$S/card-own2-z1" "--min-weight 1"
disco_card smoke-own3-card "$S/own3.npz" cdev8 $SK "$S/card-own3" "--min-weight 1"
smoke_ok || { echo "FATAL: the smoke failed ($rc_total legs)"; exit 1; }
rm -f "$S"/*.npz

# ---- H: EH98 against CAMB linear spectrum, same seed, 40 steps, cgh64
H=$WORK/H
mkdir -p "$H"
inexor_ics H-ics-eh cgh64 "$H/ics-eh"
inexor_ics H-ics-camb cgh64 "$H/ics-camb" --pk-table "$TABLE"
inexor_run H-eh-k40 cgh64 "$H/ics-eh" 40 ""
inexor_run H-camb-k40 cgh64 "$H/ics-camb" 40 ""

# ---- I: DISCO-DJ 3LPT against 2LPT at the emulator comparison's epochs, seeds 0 and 1
I=$WORK/I
mkdir -p "$I"
disco_export cgh64 "$SAME/cgh64/ics" $K "$I/grid_k120.npz" 2,1,0.5
for seed in 0 1; do
  for o in 2 3; do
    for z in 2 1 0.5 0; do
      tag=I-s$seed-lpt$o-z$z
      sz=$z; [ "$z" = 0 ] && sz=""
      disco_own "$tag" "$I/grid_k120.npz" $seed $o 1024 "$I/$tag.npz" "$sz"
      disco_card "$tag-card" "$I/$tag.npz" cgh64 $K "$I/card-$tag"
      rm -f "$I/$tag.npz"
    done
  done
done
rm -f "$I/grid_k120.npz"

echo ""; echo "=== done $(date) rc_total=$rc_total ==="
du -sh "$WORK"/* 2>/dev/null
[ "$REH" = 1 ] || sacct -j "$JOB" --format=JobID,State,Elapsed,MaxRSS,ExitCode -P 2>/dev/null
[ $rc_total -eq 0 ] || exit 1
exit 0
