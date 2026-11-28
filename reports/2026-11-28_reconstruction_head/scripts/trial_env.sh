# The settings that train_trial.sh and score_trial.sh of #486 share. Each one
# can come from the environment. HERE is the folder of the scripts.
CODE="${CODE:-$(cd "$HERE/../../.." && pwd)}"          # the code folder
CF486=/home/jupyter/cf_runs/cf-486
BASE="${BASE:-$CF486/trial}"                           # the outputs: heads, scores, logs
RUN=g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k
NAME="${RUN}_bb166k"                                   # the backbone in a tag
BB="${BB:-$CF486/ckpt/$RUN/${RUN}_166k.pth}"           # the trial backbone
BB_SHA="${BB_SHA:-8a81d82a25ba7a889996c356e34c3b6250bf3e8ad2df78aeac9f4f04a816b39a}"
SHAPE="--d-model 320 --n-heads 8 --num-layers 6"
VARIATIONS="${VARIATIONS:-block,block_wide,block_k3,block_wide_k3,linear}"
SEEDS="${SEEDS:-20260722,20260723,20260724}"           # the head seeds
STEPS="${STEPS:-30000}"
GPU="${GPU:-1}"
DEVICE="${DEVICE:-cuda}"                               # cuda, or cpu for a dry run
HEADS="$BASE/heads"; RES="$BASE/results"; LOGS="$BASE/logs"; PROBE="$BASE/probe_sync"
if [ $(( STEPS % 1000 )) -eq 0 ]; then HK="$(( STEPS / 1000 ))k"; else HK="$STEPS"; fi

log(){ echo "[$(date '+%m-%d %H:%M:%S')] [cf-486] $*"; }

# The tags of the heads, one on each line.
trial_tags(){
  local v s
  for v in ${VARIATIONS//,/ }; do
    for s in ${SEEDS//,/ }; do echo "${NAME}_h${HK}_${v}_s${s}"; done
  done
}

check_backbone(){
  [ -s "$BB" ] || { log "ABORT: no backbone at $BB"; return 1; }
  [ "$(sha256sum "$BB" | cut -d' ' -f1)" = "$BB_SHA" ] || {
    log "ABORT: the SHA-256 of $BB is not $BB_SHA"; return 1; }
}
