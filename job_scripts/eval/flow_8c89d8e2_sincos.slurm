#!/bin/bash
#SBATCH --gres=gpu:2
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=48:00:00
#SBATCH --account=torch_pr_230_tandon_priority
#SBATCH --job-name=flow_8c89d8e2_sincos
#SBATCH --output=/scratch/sd6701/salt/p-salt/logs/flow_eval/flow_8c89d8e2_sincos_%j.log
#SBATCH --error=/scratch/sd6701/salt/p-salt/logs/flow_eval/flow_8c89d8e2_sincos_%j.err
#SBATCH --requeue                # permit self-requeue after a crash (see torchrun wrapper)
#SBATCH --open-mode=append       # requeued attempt appends to the SAME %j log

# ---------------------------------------------------------------------------
# Optical-flow probe (MPI-Sintel) of the V-JEPA student checkpoint 8c89d8e2,
# run with p-salt's flow code. The encoder is frozen by p-salt's
# vjepa_flow_wrapper; only the IterativeLatentMotion decoder + DPT head train.
#
# Needs the decoder pos-embed fix (2D sin-cos init, _init_pair_sincos_) in
# p-salt's app/eval/flow/croco/models/latent_motion.py. Without it the decoder
# is position-blind for RoPE encoders and flow collapses to the zero-flow
# baseline (EPE ~24.1 on subval).
#
# 2xH100, batch 8/GPU (eff. 16) -- same as the earlier ef7d8b22 / 8f00b836
# flow runs, so the numbers stay comparable. Only lr changes (2e-5 -> 1e-4).
#
# Dual-account submission (first to start wins, the other cancels itself):
#     sbatch /scratch/sd6701/tdv/job_scripts/eval/flow_8c89d8e2_sincos.slurm
#     sbatch --account=torch_pr_230_tandon_advanced /scratch/sd6701/tdv/job_scripts/eval/flow_8c89d8e2_sincos.slurm
#
# Healthy run: AVG_EPE clearly below 24.1 within the first 1-3 epochs.
# ---------------------------------------------------------------------------

REPO=/scratch/sd6701/salt/p-salt

# -- First-to-start wins (dual-account submission) ----------------------------
# Same logic as p-salt's teacher/student sbatch scripts: both submissions share
# --job-name, so whichever starts first cancels the still-pending sibling. If
# both start in the same scheduling cycle, the lower job id survives.
# On a requeued attempt the sibling is already gone, so this is a no-op.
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
source /scratch/sd6701/miniconda3/etc/profile.d/conda.sh
conda activate salt

export LD_LIBRARY_PATH=/scratch/sd6701/miniconda3/envs/salt/lib:${LD_LIBRARY_PATH:-}
export WANDB_MODE=online
export WANDB__SERVICE_WAIT=300
export PYTHONPATH=${REPO}:${PYTHONPATH:-}

SRC_CKPT=${REPO}/results/student_ssv2_500ep/framelocal_tube1_T_bidir_decbidir_mse_fps4/checkpoints/8c89d8e2/last/checkpoint.pth
CKPT_DIR=${REPO}/results/flow_ckpts/8c89d8e2_last
CKPT=${CKPT_DIR}/checkpoint.pth
RUN=flow-student_500ep_framelocal_tube1_bidir_8c89d8e2_sincos_lr1e-4
OUT=${REPO}/results/flow_eval/${RUN}

mkdir -p "${OUT}" "${CKPT_DIR}" "${REPO}/logs/flow_eval"
cd "${REPO}"

# Work on a copy so the pretraining run's checkpoint is never touched.
if [[ ! -f "${CKPT}" ]]; then
  echo "copying checkpoint -> ${CKPT}"
  cp -v "${SRC_CKPT}" "${CKPT}" || { echo "checkpoint copy failed"; exit 1; }
fi

grep -q "_init_pair_sincos_" app/eval/flow/croco/models/latent_motion.py \
  || { echo "p-salt latent_motion.py is NOT patched (no _init_pair_sincos_) - aborting"; exit 1; }

# Resume from this run's own last flow checkpoint on a requeue (or a manual
# resubmit); a fresh run starts from epoch 0.
RESUME_ARGS=()
if [[ -f "${OUT}/checkpoint-last.pth" ]]; then
  echo "resuming from ${OUT}/checkpoint-last.pth (restart ${SLURM_RESTART_COUNT:-0})"
  RESUME_ARGS=(--resume "${OUT}/checkpoint-last.pth")
fi

echo "node : $(hostname)   job: ${SLURM_JOB_ID}   account: ${SLURM_JOB_ACCOUNT:-?}"
echo "ckpt : ${CKPT}"
echo "out  : ${OUT}"

if ! torchrun --standalone --nproc_per_node=2 app/eval/flow/train_midway.py flow \
    --wandb_project rethinking-jepa --wandb_run_name "${RUN}" \
    --pretrained "${CKPT}" --patch_size 16 \
    --motion_depth 4 --feature_block_type cross --decoder_feature_mode motion2-forward \
    --gating_type pred-vector --gating_bias 4 --no_pred_pos_embed \
    --dataset "40*MPISintel('subtrain_cleanpass')+40*MPISintel('subtrain_finalpass')+4*FlyingChairs('train')" \
    --val_dataset "MPISintel('subval_cleanpass')+MPISintel('subval_finalpass')" \
    --dataset_dirs MPISintel=/scratch/sd6701/datasets/MPI-Sintel/ FlyingChairs=/scratch/sd6701/datasets/FlyingChairs_release \
    --img_per_epoch 30000 --batch_size 8 --crop 224 224 --epochs 60 \
    --criterion "LaplacianLossBounded()" --lr 1e-4 --num_workers 14 --amp 1 \
    --val_overlap 0.5 --eval_every 1 --log_flow_stack_every 10000 \
    --output_dir "${OUT}" "${RESUME_ARGS[@]}"; then
  echo "torchrun failed (restart count ${SLURM_RESTART_COUNT:-0})"
  # Capped so a deterministic crash (bad arg, import error) cannot requeue-loop.
  if [[ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]]; then
    echo "requeueing job ${SLURM_JOB_ID}"
    scontrol requeue "${SLURM_JOB_ID}"
  else
    echo "restart limit reached; NOT requeueing"
  fi
  exit 1
fi
