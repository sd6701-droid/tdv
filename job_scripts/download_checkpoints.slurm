#!/bin/bash
### SLURM ###  CPU-only job -- no --gres=gpu, this is pure network + disk I/O.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_230_tandon_priority
#SBATCH --job-name=tdv_dl_ckpts
#SBATCH --output=/scratch/sd6701/tdv/logs/slurm/tdv_dl_ckpts_%j.log

# ---------------------------------------------------------------------------
# Downloads the released TDV checkpoints from the Hugging Face Hub.
#
#   sbatch job_scripts/download_checkpoints.slurm
#   sbatch --export=ALL,DEST=/other/path job_scripts/download_checkpoints.slurm
#
# REQUIRES OUTBOUND INTERNET ON THE COMPUTE NODE. Many clusters firewall
# compute nodes; the connectivity check below fails fast and tells you to run
# on a login node instead of burning the allocation on a hung transfer.
#
# If your site needs a proxy, export it here, e.g.:
#   export https_proxy=http://proxy.example.edu:3128
# ---------------------------------------------------------------------------

set -uo pipefail

REPO_ID="${REPO_ID:-ninaddaithankar/tdv}"
DEST="${DEST:-/scratch/sd6701/tdv/pretrained}"

# Keep the HF cache off $HOME -- home quotas are small and these are multi-GB.
export HF_HOME="${HF_HOME:-/scratch/sd6701/hf_cache}"

source /scratch/sd6701/miniconda3/etc/profile.d/conda.sh
conda activate tdv

mkdir -p "${HF_HOME}" "${DEST}" /scratch/sd6701/tdv/logs/slurm

echo "node : $(hostname)"
echo "repo : ${REPO_ID}"
echo "dest : ${DEST}"
echo "cache: ${HF_HOME}"

# -- fail fast if the compute node cannot reach huggingface.co
if ! curl -sSf --max-time 20 -o /dev/null https://huggingface.co; then
    echo
    echo "ERROR: no outbound HTTPS from $(hostname)."
    echo "Compute nodes here appear to be firewalled. Run the download on a"
    echo "login node instead:  bash download_tdv_checkpoints.sh"
    echo "(or set https_proxy at the top of this script if your site uses one)"
    exit 1
fi

python - "$REPO_ID" "$DEST" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download

repo, dest = sys.argv[1], sys.argv[2]

files = sorted(f for f in HfApi().list_repo_files(repo) if f.startswith("checkpoints/"))
print(f"\n{len(files)} file(s) under checkpoints/:")
for f in files:
    print("  ", f)
if not files:
    sys.exit("nothing to download under checkpoints/ -- check REPO_ID")

path = snapshot_download(
    repo_id=repo,
    repo_type="model",
    allow_patterns=["checkpoints/**"],   # skip README/configs at the repo root
    local_dir=dest,
    max_workers=8,          # downloads always resume; no resume_download arg needed
)
print(f"\ndownloaded to: {path}")
PY
status=$?

echo
echo "--- contents ---"
find "${DEST}/checkpoints" -type f -printf '%s\t%p\n' 2>/dev/null | sort -rn | numfmt --field=1 --to=iec
du -sh "${DEST}" 2>/dev/null

exit $status
