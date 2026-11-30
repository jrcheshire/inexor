#!/bin/bash
#SBATCH -J gh-review-r2
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 10:00:00
#SBATCH -o gh-review-r2-%j.log
# The small runs behind the second revision of the paper, packed into ONE GH200 job. Inputs are
# the v0.1.0 same-ICs job (512^3 cgh64 ICs, its float64 checkpoint and card) and the v0.1.0
# 4096^3 one-GB200 run (CAMB ICs, snapshots at steps 63/84/99, final checkpoint). Every arm
# compared against a v0.1.0 run uses nearest drift rounding.
#
#   A  DISCO-DJ at its default 4th-order gradient against the ik gradient inexor uses, from
#      the cgh64 ICs, single precision on a 1024^3 mesh, at z = 1 and z = 0: cards, and density
#      / momentum fields of one over the other
#   B  low-k power of the 4096^3 ICs and its four epochs, streamed slab by slab
#      (scripts/validation/lowk_growth.py): P(k, z) / P(k, z = 9) against linear growth
#   C  inexor at cgh64 with 512-cell tiles (preset cgh64-tile512, the tile size of the 4096^3
#      and 8192^3 runs), nearest: card, export, fields against DISCO-DJ ik
#   D  inexor at cgh64 under stochastic drift rounding (main's default): card, export, fields
#      against DISCO-DJ ik; and nearest again, gated byte for byte (checkpoint) and field for
#      field (card) against the v0.1.0 job's
#   E  DISCO-DJ step ladder in floating point (ik, single, 1024^3 mesh): 40, 60, 80, 160, 240
#      steps (120 is A's)
#   F  DISCO-DJ from its own white noise (seed 0) with 2LPT and with 3LPT ICs at z = 9 (exact
#      growth), 120 steps, ik: cards and fields of 3LPT over 2LPT
#   G  inexor at c-1024 (1024^3) with float64 and float32 fine tiles, nearest, 120 steps each
#      from one set of device-generated ICs: step time, peaks, cards
#
# Required: INEXOR_RUNS (run root), DISCO_SRC (DISCO-DJ project checkout), SAME_ICS (the v0.1.0
# same-ICs work dir, holding cgh64/ics and cgh64/inexor-float64/{ckpt,prod}), HERO_ICS (the
# 4096^3 CAMB IC dir), HERO_RUN (the 4096^3 run dir, holding snapshots/step00{63,84,99}/gen0 and
# ckpt/gen1 at step 120). Optional: INEXOR_SRC (default the submission dir), REHEARSAL=1 (laptop:
# no env guards, every python leg echoed, inputs not checked). The account is passed with -A:
#   INEXOR_RUNS=$SCRATCH/inexor_runs DISCO_SRC=$HOME/src/disco-mocks \
#     SAME_ICS=$SCRATCH/inexor_runs/gh-same-ics-1068869 \
#     HERO_ICS=$SCRATCH/inexor_runs/c-hero-v010-camb-ics \
#     HERO_RUN=$SCRATCH/inexor_runs/c-hero-v010-gb1-k120 \
#     sbatch -A <account> scripts/compare/gh_review_round2_vista.sbatch
#
# Guards and the cdev8 smoke are fatal; every later leg records its rc and the job continues,
# a leg whose input is missing is reported and skipped, and the job exits 1 if any leg failed.
# Wall, estimated: guards ~10 min, smoke ~10, A ~25, B 30-75, C ~25, D ~45, E ~30, F ~15,
# G ~2.4 h: 5-6.5 h; 10 h requested.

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
HICS=${HERO_ICS:?set HERO_ICS to the 4096^3 IC dir}
HRUN=${HERO_RUN:?set HERO_RUN to the 4096^3 run dir}
[ -f "$INEXOR/src/inexor/engine.py" ] || { echo "FATAL: not an inexor checkout: $INEXOR"; exit 1; }
JOB=${SLURM_JOB_ID:-rehearsal}
WORK=$RUNS/gh-review-r2-$JOB
T=$WORK/trace
mkdir -p "$T"

# one allocator policy and no compilation cache for every leg of both codes (as the same-ICs
# job, so timings and peaks compare with it)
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
VC=scripts/validation/velocity_compare.py
# job_lib's gates (same_ckpt, same_card, card_diff) run their python as $PY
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
  for f in "$SAME/cgh64/ics/manifest.json" "$SAME/cgh64/inexor-float64/ckpt/gen0/manifest.json" \
           "$SAME/cgh64/inexor-float64/prod/realization_pk.json" "$HICS/manifest.json" \
           "$HRUN/snapshots/step0063/gen0/manifest.json" "$HRUN/snapshots/step0084/gen0/manifest.json" \
           "$HRUN/snapshots/step0099/gen0/manifest.json" "$HRUN/ckpt/gen1/manifest.json"; do
    [ -f "$f" ] || { echo "missing $f"; bad=1; }
  done
  # the final state must be step 120 at a = 1 (the generations alternate)
  "$PY" -c "
import json, sys
p = json.load(open('$HRUN/ckpt/gen1/manifest.json'))['provenance']
print('HERO ckpt/gen1: step', p['step'], 'a', p['a'])
sys.exit(not (p['step'] == 120 and p['a'] == 1.0))" || { echo "ckpt/gen1 is not step 120"; bad=1; }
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
# inexor_run TAG PRESET ICS KSTEPS FINE_DTYPE ROUNDING CARD_EXTRA: preflight, run, card into
# $WORK/TAG/{ckpt,prod}; soft legs. ROUNDING is nearest or stochastic.
inexor_run () {
  local tag=$1 P=$2 ICS=$3 KS=$4 FD=$5 RND=$6 mw=$7
  local W=$WORK/$tag
  local CKPT=$W/ckpt PROD=$W/prod R="--drift-rounding $RND"
  mkdir -p "$W" "$PROD"
  soft "$tag-preflight" ipy $MT --out "$T/$tag-preflight.jsonl" -- \
    $DEV preflight --preset "$P" --workdir "$ICS" --cards 1 --card "$W/preflight.json" \
    --scratch "$RUNS" $MEMBIND $LAYOUT --fine-dtype "$FD" $R
  soft "$tag-run" ipy $MT --out "$T/$tag-run.jsonl" -- \
    $DEV run --preset "$P" --workdir "$ICS" --cards 1 --card "$W/run.json" --k-steps "$KS" \
    --stop-at "$KS" --timed-last $MEMBIND --beat 60 $LAYOUT --fine-dtype "$FD" $R \
    --checkpoint-dir "$CKPT" --checkpoint-every "$KS"
  ln -sfn "$CKPT" "$PROD/ckpt"
  need "$tag-card" "$CKPT/gen0/manifest.json" && \
    soft "$tag-card" icpu scripts/run/realization.py card --config "$P" --workdir "$PROD" \
      --k-steps "$KS" $LAYOUT --fine-dtype "$FD" $R --heartbeat 60 --tile-workers 8 \
      --card-pool $mw
}
inexor_export () {  # TAG PRESET ROUNDING KSTEPS
  local W=$WORK/$1
  need "$1-export" "$W/ckpt/gen0/manifest.json" && \
    soft "$1-export" icpu scripts/run/realization.py export --config "$2" --workdir "$W/prod" \
      --k-steps "$4" $LAYOUT --drift-rounding "$3" --heartbeat 60
}
# disco_export PRESET ICS KSTEPS OUT [SNAPSHOT_Z]
disco_export () {
  local snap=(); [ -n "${5:-}" ] && snap=(--snapshot-z "$5")
  soft "disco-export-$1-k$3" icpu $DRV export --config "$1" --ic-dir "$2" --k-steps "$3" \
    ${snap[@]+"${snap[@]}"} --out "$4"
}
# disco_evolve NAME IN NMESH GRAD OUT [STOP_Z]
disco_evolve () {
  local stop=(); [ -n "${6:-}" ] && stop=(--stop-z "$6")
  need "$1" "$2" && soft "$1" dpy $MT --out "$T/$1.jsonl" -- \
    $DRV evolve --in "$2" --n-mesh "$3" --precision single --grad-kernel-order "$4" \
    ${stop[@]+"${stop[@]}"} --out "$5"
}
# disco_card NAME NPZ PRESET KSTEPS WORKDIR [CARD_EXTRA]
disco_card () {
  need "$1" "$2" && soft "$1" icpu $DRV card --in "$2" -- --config "$3" --k-steps "$4" \
    --workdir "$5" --coarse-match-order 3 $LAYOUT ${6:-}
}
# fields NAME OUT A_FLAG A B NMESH: velocity_compare, side A (--inexor DIR or --disco-a NPZ)
fields () {
  need "$1" "$4" "$5" && soft "$1" icpu $VC "$3" "$4" --disco "$5" --n-mesh "$6" --out "$2"
}
crc_gate () {  # NAME A B: checkpoints byte for byte (job_lib same_ckpt)
  need "$1" "$2" "$3" && soft "$1" same_ckpt "$2" "$3"
}
card_gate () {  # NAME A B: cards field for field (job_lib same_card), then the per-bin diff
  need "$1" "$2" "$3" && { soft "$1" same_card "$2" "$3"; card_diff "$2" "$3"; }
}

# ---- smoke (fatal): every leg type at cdev8, 20 steps
SK=20
S=$WORK/smoke
mkdir -p "$S"
smoke_ok () { [ "$REH" = 1 ] || [ $rc_total -eq 0 ]; }
leg smoke-ics ipy $MT --out "$T/smoke-ics.jsonl" -- \
  scripts/run/realization.py ics --config cdev8 --workdir "$S/ics" --generator device
inexor_run smoke-inexor cdev8 "$S/ics" $SK float64 nearest "--min-weight 1"
inexor_export smoke-inexor cdev8 nearest $SK
disco_export cdev8 "$S/ics" $SK "$S/disco_in.npz" 1
disco_evolve smoke-disco-g0-z1 "$S/disco_in.npz" 256 0 "$S/g0-z1.npz" 1
disco_evolve smoke-disco-g4-z1 "$S/disco_in.npz" 256 4 "$S/g4-z1.npz" 1
disco_card smoke-disco-card "$S/g4-z1.npz" cdev8 $SK "$S/card-g4-z1" "--min-weight 1"
fields smoke-fields-disco "$S/fields-g4-g0.json" --disco-a "$S/g4-z1.npz" "$S/g0-z1.npz" 128
need smoke-own "$S/disco_in.npz" && soft smoke-own dpy $DRV evolve-own --grid-from "$S/disco_in.npz" \
  --lpt-order 3 --n-mesh 256 --precision single --out "$S/own3.npz"
disco_card smoke-own-card "$S/own3.npz" cdev8 $SK "$S/card-own3" "--min-weight 1"
need smoke-lowk "$S/ics/manifest.json" "$WORK/smoke-inexor/ckpt/gen0/manifest.json" && \
  soft smoke-lowk ipy scripts/validation/lowk_growth.py --state "ics:$S/ics" \
    --state "end:$WORK/smoke-inexor/ckpt/gen0" --n-mesh 64 --k-max 1.0 --chunk-rows 65536 \
    --out "$S/lowk.json"
crc_gate smoke-crc-self "$WORK/smoke-inexor/ckpt" "$WORK/smoke-inexor/ckpt"
smoke_ok || { echo "FATAL: the smoke failed ($rc_total legs)"; exit 1; }
rm -f "$S"/*.npz

# ---- A: DISCO-DJ default gradient against ik, z = 1 and z = 0
CICS=$SAME/cgh64/ics
A=$WORK/A
mkdir -p "$A"
disco_export cgh64 "$CICS" $K "$A/disco_in_k120.npz" 1
for g in 0 4; do
  disco_evolve "A-disco-g$g-z1" "$A/disco_in_k120.npz" 1024 $g "$A/g$g-z1.npz" 1
  disco_evolve "A-disco-g$g-z0" "$A/disco_in_k120.npz" 1024 $g "$A/g$g-z0.npz"
  for z in 1 0; do
    disco_card "A-card-g$g-z$z" "$A/g$g-z$z.npz" cgh64 $K "$A/card-g$g-z$z"
  done
done
for z in 1 0; do
  fields "A-fields-g4-g0-z$z" "$A/fields-g4-g0-z$z.json" --disco-a "$A/g4-z$z.npz" "$A/g0-z$z.npz" 512
done
# the rerun ik arm against the v0.1.0 job's (same commit of DISCO-DJ, same ICs)
need A-card-g0-vs-v010 "$A/card-g0-z0/disco_pk.json" && \
  card_diff "$SAME/cgh64/card-disco-chunk-all/disco_pk.json" "$A/card-g0-z0/disco_pk.json"

# ---- B: low-k growth of the 4096^3 run
mkdir -p "$WORK/B"
soft B-lowk ipy $MT --out "$T/B-lowk.jsonl" -- scripts/validation/lowk_growth.py \
  --state "z9:$HICS" --state "step63:$HRUN/snapshots/step0063/gen0" \
  --state "step84:$HRUN/snapshots/step0084/gen0" --state "step99:$HRUN/snapshots/step0099/gen0" \
  --state "step120:$HRUN/ckpt/gen1" --n-mesh 1024 --k-max 0.4 --out "$WORK/B/lowk_hero.json"

# ---- C: 512-cell tiles at cgh64, nearest
inexor_run C-tile512 cgh64-tile512 "$CICS" $K float64 nearest ""
inexor_export C-tile512 cgh64-tile512 nearest $K
fields C-fields-tile512-ik "$WORK/C-tile512/fields-vs-g0.json" --inexor \
  "$WORK/C-tile512/prod/export" "$A/g0-z0.npz" 512
need C-card-vs-v010 "$WORK/C-tile512/prod/realization_pk.json" && \
  card_diff "$SAME/cgh64/inexor-float64/prod/realization_pk.json" "$WORK/C-tile512/prod/realization_pk.json"

# ---- D: stochastic rounding at cgh64; nearest gated against v0.1.0
inexor_run D-stochastic cgh64 "$CICS" $K float64 stochastic ""
inexor_export D-stochastic cgh64 stochastic $K
fields D-fields-stochastic-ik "$WORK/D-stochastic/fields-vs-g0.json" --inexor \
  "$WORK/D-stochastic/prod/export" "$A/g0-z0.npz" 512
need D-card-stochastic-vs-v010 "$WORK/D-stochastic/prod/realization_pk.json" && \
  card_diff "$SAME/cgh64/inexor-float64/prod/realization_pk.json" "$WORK/D-stochastic/prod/realization_pk.json"
inexor_run D-nearest cgh64 "$CICS" $K float64 nearest ""
crc_gate D-ckpt-nearest-vs-v010 "$SAME/cgh64/inexor-float64/ckpt" "$WORK/D-nearest/ckpt"
card_gate D-card-nearest-vs-v010 "$SAME/cgh64/inexor-float64/prod/realization_pk.json" \
  "$WORK/D-nearest/prod/realization_pk.json"

# ---- E: DISCO-DJ step ladder in floating point (120 steps is A's g0-z0)
for KS in 40 60 80 160 240; do
  disco_export cgh64 "$CICS" $KS "$WORK/E/disco_in_k$KS.npz"
  disco_evolve "E-disco-k$KS" "$WORK/E/disco_in_k$KS.npz" 1024 0 "$WORK/E/g0-k$KS.npz"
  disco_card "E-card-k$KS" "$WORK/E/g0-k$KS.npz" cgh64 $KS "$WORK/E/card-k$KS"
  rm -f "$WORK/E/disco_in_k$KS.npz" "$WORK/E/g0-k$KS.npz"
done

# ---- F: DISCO-DJ's own 2LPT and 3LPT ICs at z = 9, seed 0
mkdir -p "$WORK/F"
for o in 2 3; do
  need "F-own-lpt$o" "$A/disco_in_k120.npz" && soft "F-own-lpt$o" dpy $MT \
    --out "$T/F-own-lpt$o.jsonl" -- $DRV evolve-own --grid-from "$A/disco_in_k120.npz" \
    --seed 0 --lpt-order $o --n-mesh 1024 --precision single --out "$WORK/F/own$o.npz"
  disco_card "F-card-lpt$o" "$WORK/F/own$o.npz" cgh64 $K "$WORK/F/card-lpt$o"
done
fields F-fields-3lpt-2lpt "$WORK/F/fields-3lpt-2lpt.json" --disco-a "$WORK/F/own3.npz" \
  "$WORK/F/own2.npz" 512
rm -f "$WORK/F"/*.npz "$A/disco_in_k120.npz"

# ---- G: float64 against float32 fine tiles at 1024^3, nearest
G=$WORK/G
mkdir -p "$G"
soft G-ics ipy $MT --out "$T/G-ics.jsonl" -- \
  scripts/run/realization.py ics --config c-1024 --workdir "$G/ics" --generator device
if need G-runs "$G/ics/manifest.json"; then
  inexor_run G-f64 c-1024 "$G/ics" $K float64 nearest ""
  inexor_run G-f32 c-1024 "$G/ics" $K float32 nearest ""
  need G-card-f32-vs-f64 "$WORK/G-f64/prod/realization_pk.json" "$WORK/G-f32/prod/realization_pk.json" && \
    card_diff "$WORK/G-f64/prod/realization_pk.json" "$WORK/G-f32/prod/realization_pk.json"
fi

echo ""; echo "=== done $(date) rc_total=$rc_total ==="
du -sh "$WORK"/* 2>/dev/null
[ "$REH" = 1 ] || sacct -j "$JOB" --format=JobID,State,Elapsed,MaxRSS,ExitCode -P 2>/dev/null
[ $rc_total -eq 0 ] || exit 1
exit 0
