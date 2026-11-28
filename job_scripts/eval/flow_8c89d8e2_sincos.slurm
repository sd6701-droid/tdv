#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --account=torch_pr_230_tandon_priority
#SBATCH --job-name=flow_8c89_sincos
#SBATCH --output=/scratch/sd6701/salt/p-salt/logs/flow_eval/flow_%j.log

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
#   sbatch /scratch/sd6701/tdv/job_scripts/eval/flow_8c89d8e2_sincos.slurm
#
# Healthy run: AVG_EPE clearly below 24.1 within the first 1-3 epochs.
# ---------------------------------------------------------------------------

set -euo pipefail
source /scratch/sd6701/miniconda3/etc/profile.d/conda.sh
conda activate salt

REPO=/scratch/sd6701/salt/p-salt
SRC_CKPT=$REPO/results/student_ssv2_500ep/framelocal_tube1_T_bidir_decbidir_mse_fps4/checkpoints/8c89d8e2/last/checkpoint.pth
CKPT_DIR=$REPO/results/flow_ckpts/8c89d8e2_last
CKPT=$CKPT_DIR/checkpoint.pth
RUN=flow-student_500ep_framelocal_tube1_bidir_8c89d8e2_sincos_lr1e-4
OUT=$REPO/results/flow_eval/$RUN

mkdir -p "$OUT" "$CKPT_DIR" "$REPO/logs/flow_eval"
cd "$REPO"
export PYTHONPATH=$REPO:${PYTHONPATH:-}

# Work on a copy so the pretraining run's checkpoint is never touched.
if [[ ! -f "$CKPT" ]]; then
    echo "copying checkpoint -> $CKPT"
    cp -v "$SRC_CKPT" "$CKPT"
fi

grep -q "_init_pair_sincos_" app/eval/flow/croco/models/latent_motion.py \
    || { echo "p-salt latent_motion.py is NOT patched (no _init_pair_sincos_) - aborting"; exit 1; }

echo "node : $(hostname)"
echo "ckpt : $CKPT"
echo "out  : $OUT"

torchrun --standalone --nproc_per_node=2 app/eval/flow/train_midway.py flow \
    --wandb_project rethinking-jepa --wandb_run_name "$RUN" \
    --pretrained "$CKPT" --patch_size 16 \
    --motion_depth 4 --feature_block_type cross --decoder_feature_mode motion2-forward \
    --gating_type pred-vector --gating_bias 4 --no_pred_pos_embed \
    --dataset "40*MPISintel('subtrain_cleanpass')+40*MPISintel('subtrain_finalpass')+4*FlyingChairs('train')" \
    --val_dataset "MPISintel('subval_cleanpass')+MPISintel('subval_finalpass')" \
    --dataset_dirs MPISintel=/scratch/sd6701/datasets/MPI-Sintel/ FlyingChairs=/scratch/sd6701/datasets/FlyingChairs_release \
    --img_per_epoch 30000 --batch_size 8 --crop 224 224 --epochs 60 \
    --criterion "LaplacianLossBounded()" --lr 1e-4 --num_workers 14 --amp 1 \
    --val_overlap 0.5 --eval_every 1 --log_flow_stack_every 10000 \
    --output_dir "$OUT"
