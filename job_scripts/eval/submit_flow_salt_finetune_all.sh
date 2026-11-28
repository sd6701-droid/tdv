#!/bin/bash
# Fine-tune SALT/V-JEPA encoders on MPI-Sintel flow, one job per checkpoint,
# each submitted under BOTH accounts (first to start wins; sibling cancels).
#
# Jobs train from the COPIES in p-salt/results/flow_ckpts/<TAG>_last/, never
# from the pretraining runs' own checkpoints. Missing copies are made here, on
# the login node, before anything is queued (and verified by sha256).
#
#   bash /scratch/sd6701/tdv/job_scripts/eval/submit_flow_salt_finetune_all.sh
#   DRY_RUN=1 bash .../submit_flow_salt_finetune_all.sh     # copy nothing, submit nothing
#   ONLY=8c89d8e2 bash .../submit_flow_salt_finetune_all.sh # just one checkpoint
#
# Add or remove checkpoints in ORIG. A bare run id as the value is resolved
# with `find` under p-salt/results (must match exactly one */<id>/last/checkpoint.pth).

set -euo pipefail

REPO=/scratch/sd6701/salt/p-salt
FLOW_CKPTS=${REPO}/results/flow_ckpts
SCRIPT=/scratch/sd6701/tdv/job_scripts/eval/flow_salt_finetune.slurm
ACCOUNTS=(torch_pr_230_tandon_priority torch_pr_230_tandon_advanced)

# TAG => original pretraining checkpoint (only read once, to make the copy)
declare -A ORIG=(
  [8c89d8e2]=${REPO}/results/student_ssv2_500ep/framelocal_tube1_T_bidir_decbidir_mse_fps4/checkpoints/8c89d8e2/last/checkpoint.pth
  [ef7d8b22]=${REPO}/results/student_ssv2_causal_proposed_flex_tube1/checkpoints/ef7d8b22/last/checkpoint.pth
  [8f00b836]=8f00b836
)

# Both p-salt fixes must be in place before anything is queued.
grep -q "_init_pair_sincos_" "${REPO}/app/eval/flow/croco/models/latent_motion.py" \
  || { echo "p-salt lacks the sin-cos pos-embed fix"; exit 1; }
python /scratch/sd6701/tdv/job_scripts/eval/patch_psalt_flow_finetune.py --check >/dev/null \
  || { echo "p-salt lacks --finetune_encoder: run patch_psalt_flow_finetune.py first"; exit 1; }

for TAG in "${!ORIG[@]}"; do
  [[ -n "${ONLY:-}" && "${TAG}" != "${ONLY}" ]] && continue
  COPY=${FLOW_CKPTS}/${TAG}_last/checkpoint.pth
  echo "== ${TAG}"

  if [[ ! -f "${COPY}" ]]; then
    SRC=${ORIG[$TAG]}
    if [[ ! -f "${SRC}" ]]; then
      mapfile -t HITS < <(find "${REPO}/results" -path "*/${SRC}/last/checkpoint.pth" -not -path "${FLOW_CKPTS}/*" 2>/dev/null)
      if [[ ${#HITS[@]} -ne 1 ]]; then
        echo "   SKIP: '${SRC}' matched ${#HITS[@]} checkpoints: ${HITS[*]:-none}"
        continue
      fi
      SRC=${HITS[0]}
    fi
    echo "   copy: ${SRC}"
    echo "      -> ${COPY}"
    if [[ -z "${DRY_RUN:-}" ]]; then
      mkdir -p "$(dirname "${COPY}")"
      cp "${SRC}" "${COPY}"
      A=$(sha256sum "${SRC}" | cut -d' ' -f1); B=$(sha256sum "${COPY}" | cut -d' ' -f1)
      [[ "${A}" == "${B}" ]] || { echo "   sha256 mismatch after copy - aborting"; rm -f "${COPY}"; exit 1; }
    fi
  else
    echo "   using existing copy: ${COPY}"
  fi

  for ACC in "${ACCOUNTS[@]}"; do
    CMD=(sbatch --job-name="flowft_${TAG}" --account="${ACC}"
         --export="ALL,TAG=${TAG},CKPT_SRC=${COPY}" "${SCRIPT}")
    if [[ -n "${DRY_RUN:-}" ]]; then echo "   ${CMD[*]}"; else "${CMD[@]}"; fi
  done
done

if [[ -z "${DRY_RUN:-}" ]]; then squeue --me; fi
