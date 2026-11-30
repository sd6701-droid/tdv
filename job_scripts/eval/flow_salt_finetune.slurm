#!/bin/bash
#SBATCH --gres=gpu:2
#SBATCH --constraint=l40s
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --account=torch_pr_230_tandon_priority
#SBATCH --job-name=flowft
#SBATCH --output=/scratch/sd6701/salt/p-salt/logs/flow_eval/flowft_%x_%j.log
#SBATCH --error=/scratch/sd6701/salt/p-salt/logs/flow_eval/flowft_%x_%j.err
#SBATCH --requeue                # permit self-requeue after a crash (see torchrun wrapper)
#SBATCH --open-mode=append       # requeued attempt appends to the SAME %j log

# ---------------------------------------------------------------------------
# MPI-Sintel optical flow with the V-JEPA / SALT encoder FINE-TUNED together
# with the flow decoder + DPT head (TDV's flow protocol), using p-salt's code.
# One script for every checkpoint: pass the checkpoint and a short tag.
#
# Requires in p-salt (the script aborts if either is missing):
#   * decoder pos-embed fix  (_init_pair_sincos_ in croco/models/latent_motion.py)
#   * --finetune_encoder     (python /scratch/sd6701/tdv/job_scripts/eval/patch_psalt_flow_finetune.py)
#   * --pred_pos_embed       (python /scratch/sd6701/tdv/job_scripts/eval/patch_psalt_flow_pred_pos.py)
#     RoPE encoders give the predictor no absolute position; the DPT head reads
#     only predictor outputs, so without it flow sits at zero-flow (EPE ~24.1).
#
# Submit (dual account, first to start wins). Use the SAME --job-name for the
# two submissions of one checkpoint and a DIFFERENT one per checkpoint:
#
#   S=/scratch/sd6701/tdv/job_scripts/eval/flow_salt_finetune.slurm
#   E="ALL,TAG=8c89d8e2,CKPT_SRC=/scratch/.../8c89d8e2/last/checkpoint.pth"
#   sbatch --job-name=flowft_8c89d8e2 --export="$E" $S
#   sbatch --job-name=flowft_8c89d8e2 --export="$E" --account=torch_pr_230_tandon_advanced $S
#
# DPT hooks: p-salt's auto default for a 12-block encoder is [11,19,27,35] =
# img1's last encoder layer + three PREDICTOR outputs. img2 then reaches the
# head only through the 10 global motion tokens, and flow stays at zero-flow
# (EPE ~24.1) no matter what the pos-embeds are. TDV's working protocol
# (flow_eval.slurm) uses --hooks_idx 15 19 31 35: two of the four hooks are
# MOTION-block outputs, i.e. tokens that attended jointly over img1+img2.
# This script passes the same layout, shifted by the encoder depth
# (depth+3, depth+7, depth+19, depth+23); override with HOOKS="a b c d".
#
# Optional overrides via --export: LR (default 2e-5, TDV's fine-tune lr),
# EPOCHS (default 60, same as the earlier SALT flow runs),
# ENCODER_KEY (default "encoder"; use "target_encoder" for the EMA teacher of
# an upstream V-JEPA 2 checkpoint -- needs patch_psalt_flow_encoder_key.py).
# ---------------------------------------------------------------------------

REPO=/scratch/sd6701/salt/p-salt
TDV=/scratch/sd6701/tdv

: "${TAG:?pass TAG via --export (e.g. TAG=8c89d8e2)}"
: "${CKPT_SRC:?pass CKPT_SRC via --export (path to the pretraining checkpoint.pth)}"
LR="${LR:-2e-5}"
EPOCHS="${EPOCHS:-60}"
ENCODER_KEY="${ENCODER_KEY:-encoder}"
# FINETUNE=0 keeps the encoder frozen (decoder + DPT head only). diag_psalt_flow.py on a
# synthetic-shift task: frozen encoder leaves zero-flow within 2000 steps, fine-tuned does not.
FINETUNE="${FINETUNE:-1}"

# Training mix: Sintel + FlyingThings, as in TDV's flow protocol
# (job_scripts/eval/flow_eval.slurm). FlyingChairs was purged from /scratch;
# pass DATASET=... via --export to use another mix.
DATASET="${DATASET:-40*MPISintel('subtrain_cleanpass')+40*MPISintel('subtrain_finalpass')+4*FlyingThings('train_allpass')}"
SINTEL_ROOT=/scratch/sd6701/datasets/MPI-Sintel/
# Our copy is NOT nested FlyingThings3D/FlyingThings3D (the code's default),
# so pass the FlyingThings root directly via --dataset_dirs FlyingThings=...
FLYINGTHINGS_ROOT=/scratch/sd6701/datasets/sceneflow/FlyingThings3D

# -- First-to-start wins (dual-account submission) ----------------------------
SIBLINGS=$(squeue --me --name="${SLURM_JOB_NAME}" -h -o "%i %T" | grep -v "^${SLURM_JOB_ID} " || true)
if [[ -n "${SIBLINGS}" ]]; then
  PENDING=$(echo "${SIBLINGS}" | awk '$2=="PENDING"{print $1}')
  if [[ -n "${PENDING}" ]]; then
    echo "cancelling pending sibling job(s): ${PENDING}"
    echo "${PENDING}" | xargs -r scancel
  fi
  sleep 15
  ACTIVE=$(squeue --me --name="${SLURM_JOB_NAME}" -h -o "%i %T" | grep -v "^${SLURM_JOB_ID} " || true)
  if echo "${ACTIVE}" | awk -v me="${SLURM_JOB_ID}" '($2=="RUNNING" || $2=="CONFIGURING") && $1+0 < me+0 {found=1} END {exit !found}'; then
    echo "sibling with lower job id already running; deferring and exiting"
    exit 0
  fi
fi
# -----------------------------------------------------------------------------

set -uo pipefail
# conda's activate hooks read unset vars (e.g. the salt env's env_vars.sh reads
# $LD_LIBRARY_PATH), which aborts under `set -u` -- relax it while activating.
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
set +u
source /scratch/sd6701/miniconda3/etc/profile.d/conda.sh
conda activate salt
set -u

export LD_LIBRARY_PATH=/scratch/sd6701/miniconda3/envs/salt/lib:${LD_LIBRARY_PATH:-}
export WANDB_MODE=online
export WANDB__SERVICE_WAIT=300
export PYTHONPATH=${REPO}:${PYTHONPATH:-}

FLOW_CKPTS=${REPO}/results/flow_ckpts
# "_mhooks" = motion-block DPT hooks; also keeps this run from resuming the
# zero-flow checkpoints of the earlier *_sincos_predpos_* runs.
RUN=flowft-${TAG}_sincos_predpos_mhooks_lr${LR}_ep${EPOCHS}
[[ "${ENCODER_KEY}" != "encoder" ]] && RUN=${RUN}_${ENCODER_KEY}
FT_ARGS=(--finetune_encoder)
if [[ "${FINETUNE}" == "0" ]]; then FT_ARGS=(); RUN=${RUN}_frozen; fi
# Non-default hooks get their own output dir so they never resume another layout's checkpoint.
[[ -n "${HOOKS:-}" ]] && RUN=${RUN}_h${HOOKS// /-}
OUT=${REPO}/results/flow_eval/${RUN}

mkdir -p "${OUT}" "${REPO}/logs/flow_eval"
cd "${REPO}"

# Always train from a copy in results/flow_ckpts/, never the pretraining run's
# own checkpoint. If CKPT_SRC already is such a copy, use it as-is.
if [[ "${CKPT_SRC}" == "${FLOW_CKPTS}/"* ]]; then
  CKPT=${CKPT_SRC}
  [[ -f "${CKPT}" ]] || { echo "copied checkpoint not found: ${CKPT}"; exit 1; }
else
  CKPT=${FLOW_CKPTS}/${TAG}_last/checkpoint.pth
  if [[ ! -f "${CKPT}" ]]; then
    mkdir -p "$(dirname "${CKPT}")"
    echo "copying checkpoint ${CKPT_SRC} -> ${CKPT}"
    cp -v "${CKPT_SRC}" "${CKPT}" || { echo "checkpoint copy failed"; exit 1; }
  fi
fi

grep -q "_init_pair_sincos_" app/eval/flow/croco/models/latent_motion.py \
  || { echo "p-salt latent_motion.py lacks the sin-cos pos-embed fix - aborting"; exit 1; }
python "${TDV}/job_scripts/eval/patch_psalt_flow_finetune.py" --check \
  || { echo "p-salt lacks --finetune_encoder (run patch_psalt_flow_finetune.py) - aborting"; exit 1; }
python "${TDV}/job_scripts/eval/patch_psalt_flow_encoder_key.py" --check \
  || { echo "p-salt lacks --encoder_key (run patch_psalt_flow_encoder_key.py) - aborting"; exit 1; }
python "${TDV}/job_scripts/eval/patch_psalt_flow_pred_pos.py" --check \
  || { echo "p-salt lacks --pred_pos_embed (run patch_psalt_flow_pred_pos.py) - aborting"; exit 1; }

# Fail fast (before torchrun) if a dataset the mix needs is missing.
[[ -d "${SINTEL_ROOT}/training" ]] || { echo "MPI-Sintel missing: ${SINTEL_ROOT}/training - aborting"; exit 1; }
if [[ "${DATASET}" == *FlyingThings* ]]; then
  FT=${FLYINGTHINGS_ROOT}
  for d in frames_cleanpass frames_finalpass optical_flow/TRAIN; do
    [[ -d "${FT}/${d}" ]] || { echo "FlyingThings missing: ${FT}/${d} - aborting"; exit 1; }
  done
fi

# DPT hooks in TDV's layout, relative to this checkpoint's encoder depth.
MOTION_DEPTH=4
PREDICTOR_DEPTH=4   # train_midway.py default (not passed below)
if [[ -z "${HOOKS:-}" ]]; then
  DEPTH=$(python - "${CKPT}" "${ENCODER_KEY}" <<'PY' | tail -n 1
import sys, torch
from app.eval.adapters.vjepa_backbone import _extract_encoder_state, _infer_arch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(_infer_arch(_extract_encoder_state(ckpt, sys.argv[2]))["depth"])
PY
  )
  [[ "${DEPTH}" =~ ^[0-9]+$ ]] || { echo "could not read encoder depth from ${CKPT} (got '${DEPTH}') - aborting"; exit 1; }
  STEP=$((MOTION_DEPTH + PREDICTOR_DEPTH))
  HOOKS="$((DEPTH + MOTION_DEPTH - 1)) $((DEPTH + STEP - 1)) $((DEPTH + 2 * STEP + MOTION_DEPTH - 1)) $((DEPTH + 3 * STEP - 1))"
fi
read -r -a HOOKS_ARR <<< "${HOOKS}"
[[ ${#HOOKS_ARR[@]} -eq 4 ]] || { echo "HOOKS must be 4 integers, got '${HOOKS}' - aborting"; exit 1; }

RESUME_ARGS=()
if [[ -f "${OUT}/checkpoint-last.pth" ]]; then
  echo "resuming from ${OUT}/checkpoint-last.pth (restart ${SLURM_RESTART_COUNT:-0})"
  RESUME_ARGS=(--resume "${OUT}/checkpoint-last.pth")
fi

echo "node : $(hostname)   job: ${SLURM_JOB_ID}   account: ${SLURM_JOB_ACCOUNT:-?}"
echo "tag  : ${TAG}   lr: ${LR}   epochs: ${EPOCHS}   encoder_key: ${ENCODER_KEY}"
echo "src  : ${CKPT_SRC}"
echo "ckpt : ${CKPT}"
echo "out  : ${OUT}"
echo "data : ${DATASET}"
echo "hooks: ${HOOKS_ARR[*]}"
echo "finetune_encoder: ${FINETUNE}"

if ! torchrun --standalone --nproc_per_node=2 app/eval/flow/train_midway.py flow \
    --wandb_project rethinking-jepa --wandb_run_name "${RUN}" \
    --pretrained "${CKPT}" --patch_size 16 "${FT_ARGS[@]}" --encoder_key "${ENCODER_KEY}" \
    --motion_depth "${MOTION_DEPTH}" --predictor_depth "${PREDICTOR_DEPTH}" \
    --hooks_idx "${HOOKS_ARR[@]}" \
    --feature_block_type cross --decoder_feature_mode motion2-forward \
    --gating_type pred-vector --gating_bias 4 --pred_pos_embed \
    --dataset "${DATASET}" \
    --val_dataset "MPISintel('subval_cleanpass')+MPISintel('subval_finalpass')" \
    --dataset_dirs MPISintel="${SINTEL_ROOT}" FlyingThings="${FLYINGTHINGS_ROOT}" \
    --img_per_epoch 30000 --batch_size 8 --crop 224 224 --epochs "${EPOCHS}" \
    --criterion "LaplacianLossBounded()" --lr "${LR}" --num_workers 7 --amp 1 \
    --val_overlap 0.5 --eval_every 1 --log_flow_stack_every 10000 \
    --output_dir "${OUT}" "${RESUME_ARGS[@]}"; then
  echo "torchrun failed (restart count ${SLURM_RESTART_COUNT:-0})"
  if [[ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]]; then
    echo "requeueing job ${SLURM_JOB_ID}"
    scontrol requeue "${SLURM_JOB_ID}"
  else
    echo "restart limit reached; NOT requeueing"
  fi
  exit 1
fi
