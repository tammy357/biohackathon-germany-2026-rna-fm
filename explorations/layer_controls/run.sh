#!/bin/bash
# The whole experiment on one machine without a GPU: every layer of each model
# and of its random-weight controls, then layer_controls.py. It works in the
# clone that holds it, from any folder:
#
#     nohup bash explorations/layer_controls/run.sh > run.log 2>&1 &
#
# With the defaults below it takes about 8.5 hours on 28 cores. Everything it
# embeds is cached, so a second start continues where the first one stopped.
#
# The settings below can be given in the environment. The run on mfass_sdv
# (27,733 sequences, about 12 times vexseq_psi) uses the planted motif as its
# pilot and control, and the k-mer counts as its only reference:
#
#     MAIN=mfass_sdv CONTROLS=planted_gc_matched PILOT=planted_gc_matched \
#     REFERENCES=kmer:default SEEDS_ALL=3 SEEDS_MAIN=3 \
#     OUT=$HACKATHON_DATA/layer_controls_mfass \
#     nohup bash explorations/layer_controls/run.sh > run.log 2>&1 &
#
# On 28 cores one pass over mfass_sdv takes about 1.6 hours for RNA-FM and 2.5
# for structRFM, so 3 untrained copies take about 10 hours and 5 about 15.
# Started again with more seeds, it embeds only the copies it lacks.
#
#   pilot:      each model and one untrained copy on the smallest dataset, and
#               the analysis of that: a test of every step, after 20 minutes
#   references: trained, last layer only, for the comparison between models
#   stage A:    each model and SEEDS_ALL untrained copies, on every dataset
#   stage B:    the copies up to SEEDS_MAIN on the main dataset
# The results are written after the pilot, after stage A and after stage B.
set -u
cd "$(dirname "$0")/../.." || exit 1
# Started over ssh without a login shell, PATH can lack the folders of uv and Python.
export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:$HOME/miniforge/bin:$HOME/miniforge3/bin:/snap/bin"
command -v uv > /dev/null || { echo "!! uv is not on PATH: stopped"; exit 1; }

# Where the large files go. On the de.NBI VMs the large disk is /mnt/work.
if [ -d /mnt/work ]; then
  export UV_CACHE_DIR=${UV_CACHE_DIR:-/mnt/work/.uv-cache} HF_HOME=${HF_HOME:-/mnt/work/.hf-cache}
  export HACKATHON_DATA=${HACKATHON_DATA:-/mnt/work/data-layer-controls}
  RAW_FROM=${RAW_FROM-/mnt/work/data-run6/raw}   # earlier downloads, to save fetching them again
fi
export HACKATHON_DATA=${HACKATHON_DATA:-$PWD/data}
C=denbi-rna-fm
MODELS=${MODELS:-"rna_fm:default structrfm:mean"}              # model:variant, every layer, with controls
REFERENCES=${REFERENCES-"kmer:default structrfm:default"}      # model:variant, trained, last layer
MAIN=${MAIN:-vexseq_psi}
CONTROLS=${CONTROLS-"planted_gc_matched planted_gc vexseq_nmd"}
PILOT=${PILOT-planted_gc_matched}
SEEDS_ALL=${SEEDS_ALL:-5}      # seeds 0 to 4 on every dataset
SEEDS_MAIN=${SEEDS_MAIN:-20}   # seeds 0 to 19 on the main dataset
MIN_FREE_GB=${MIN_FREE_GB:-15}
OUT=${OUT:-$HACKATHON_DATA/layer_controls}
JOBS=${JOBS:-$(( $(nproc) > 24 ? 24 : $(nproc) ))}

mkdir -p "$OUT/logs" || exit 1
exec > >(tee -a "$OUT/run.log") 2>&1
FAILED="$OUT/failed.txt"
: > "$FAILED"
step() { echo "== $(date +%H:%M) $*"; "$@" || { echo "!! FAILED: $*"; echo "$*" >> "$FAILED"; }; }
# What the main log leaves out; logs/ keeps every line.
quiet() { grep --line-buffered -v -e '^wrote ' -e '^up to date' -e 'Warning' -e 'warnings.warn' -e 'Loading weights' -e '^[[:space:]]*$'; }

embed() {  # model:variant, dataset, and for a random-weight control its seed
  if [ -n "${3:-}" ]; then
    step uv run python -m shared.embed "${1%%:*}" $C "$2" --variant "${1#*:}" --layers all --random-seed "$3"
  else
    step uv run python -m shared.embed "${1%%:*}" $C "$2" --variant "${1#*:}" --layers all
  fi
}

chain() {  # what one model needs in a stage, the main dataset first
  local spec=$1 stage=$2 dataset seed
  case $stage in
    pilot)
      embed "$spec" "$PILOT"
      embed "$spec" "$PILOT" 0;;
    A)
      for dataset in $DATASETS; do
        embed "$spec" "$dataset"
        for seed in $(seq 0 $((SEEDS_ALL - 1))); do embed "$spec" "$dataset" "$seed"; done
      done;;
    B)
      for seed in $(seq "$SEEDS_ALL" $((SEEDS_MAIN - 1))); do embed "$spec" "$MAIN" "$seed"; done;;
  esac
}

stage() {  # one chain per model, side by side, sharing the cores
  local name=$1 spec threads chains=""
  threads=$(( $(nproc) / $(echo $MODELS | wc -w) ))
  [ "$threads" -ge 1 ] || threads=1
  for spec in $MODELS; do
    ( export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
      chain "$spec" "$name" 2>&1 | tee -a "$OUT/logs/${spec%%:*}_${spec#*:}.log" | quiet \
        | sed -u "s/^/[${spec%%:*}] /" ) &
    chains="$chains $!"
  done
  wait $chains  # by id: a bare wait would also wait for the tee that writes run.log
}

analyse() {  # the folder under $OUT that gets the tables, then the datasets
  local folder=$1
  shift
  step env OMP_NUM_THREADS=1 uv run python -m explorations.layer_controls.layer_controls \
    --datasets "$@" --models $MODELS --references $REFERENCES --seeds "$SEEDS_MAIN" \
    --out "$OUT/$folder" --jobs "$JOBS"
  tar czf "$OUT/$folder.tgz" -C "$OUT" "$folder" run.log failed.txt \
    && echo "packed $OUT/$folder.tgz ($(du -h "$OUT/$folder.tgz" | cut -f1))"
}

echo "######## SETUP $(date '+%Y-%m-%d %H:%M')"
echo "code: $(git log --oneline -1 | cut -c1-80)"
echo "data root: $HACKATHON_DATA   results: $OUT   cores: $(nproc)"
mkdir -p "$HACKATHON_DATA"
free=$(df --output=avail -BG "$HACKATHON_DATA" | tail -1 | tr -dc 0-9)
echo "free disk: $free GB"
[ "$free" -ge "$MIN_FREE_GB" ] || { echo "!! less than $MIN_FREE_GB GB free: stopped"; exit 1; }
[ -n "${RAW_FROM:-}" ] && [ -d "$RAW_FROM" ] && [ ! -d "$HACKATHON_DATA/raw" ] && cp -r "$RAW_FROM" "$HACKATHON_DATA/raw"
step uv run python -m shared.check_structure
DATASETS=""
for dataset in $MAIN $CONTROLS; do
  step uv run python -m shared.build "$dataset"
  [ -f "$HACKATHON_DATA/$C/${dataset}_test.csv.gz" ] && DATASETS="$DATASETS $dataset"
done
DATASETS=${DATASETS# }
case " $DATASETS " in *" $MAIN "*) ;; *) echo "!! $MAIN was not built: stopped"; exit 1;; esac
echo "datasets: $DATASETS"
# An out-of-date uv.lock would be rewritten by the first run, and the entries
# of that run would be stale at once (#129): update it before anything runs.
for spec in $REFERENCES $MODELS; do
  model=${spec%%:*}
  uv lock --check --project "models/$model" > /dev/null 2>&1 || {
    echo "models/$model/uv.lock was out of date: updated before anything is embedded"
    step uv lock --project "models/$model"; }
  step uv sync -q --project "models/$model"
done

case " $DATASETS " in *" $PILOT "*)
  echo "######## PILOT: each model and one untrained copy on $PILOT ($(date +%H:%M))"
  stage pilot
  echo "######## PILOT RESULTS ($(date +%H:%M))"
  analyse pilot "$PILOT"
  echo "######## THE PILOT IS DONE: every step has run once ($(date +%H:%M))";;
esac

echo "######## REFERENCES: trained, last layer ($(date +%H:%M))"
for spec in $REFERENCES; do
  for dataset in $DATASETS; do
    step uv run python -m shared.embed "${spec%%:*}" $C "$dataset" --variant "${spec#*:}"
  done
done 2>&1 | tee -a "$OUT/logs/references.log" | quiet

echo "######## STAGE A: each model and $SEEDS_ALL untrained copies, every layer, every dataset ($(date +%H:%M))"
stage A
echo "######## RESULTS AFTER STAGE A ($(date +%H:%M))"
analyse stage_a $DATASETS

if [ "$SEEDS_MAIN" -gt "$SEEDS_ALL" ]; then
  echo "######## STAGE B: untrained copies $SEEDS_ALL to $((SEEDS_MAIN - 1)) on $MAIN ($(date +%H:%M))"
  stage B
  echo "######## FINAL RESULTS ($(date +%H:%M))"
  analyse final $DATASETS
fi

echo "######## FAILED STEPS: $(wc -l < "$FAILED")"
cat "$FAILED"
echo "== ALL DONE $(date +%H:%M)"
