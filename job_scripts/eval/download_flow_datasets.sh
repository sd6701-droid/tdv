#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --job-name=flowdata
#SBATCH --output=flowdata_%x_%j.log

# ---------------------------------------------------------------------------
# Download + unpack ONE optical-flow dataset part. Submit one job per part so
# they run in parallel; every part lands in its own folder, nothing to merge.
#
#   bash  download_flow_datasets.sh <part> <datasets_root>      # run directly
#   sbatch -p <partition> --job-name=<part> download_flow_datasets.sh <part> <datasets_root>
#
# parts:
#   sintel     MPI-Sintel-complete.zip            ~5.3 GB   (enough for diag + Sintel-only training)
#   ft_clean   FlyingThings3D frames_cleanpass    ~37 GB    (PNG; the loader does not read WebP)
#   ft_final   FlyingThings3D frames_finalpass    ~43 GB
#   ft_flow    FlyingThings3D optical_flow        ~311 GB compressed; only the left camera is unpacked
#
# Result (what flow_salt_finetune.slurm / diag_psalt_flow.py expect):
#   <root>/MPI-Sintel/{training,test}/...
#   <root>/sceneflow/FlyingThings3D/{frames_cleanpass,frames_finalpass,optical_flow}/{TRAIN,TEST}/...
#
# Downloads resume (wget -c), so a killed job can simply be resubmitted. The
# archive is deleted only after it unpacked without error.
# ---------------------------------------------------------------------------
set -euo pipefail

PART="${1:?usage: download_flow_datasets.sh <sintel|ft_clean|ft_final|ft_flow> <datasets_root>}"
ROOT="${2:?usage: download_flow_datasets.sh <sintel|ft_clean|ft_final|ft_flow> <datasets_root>}"

SINTEL_URL=http://files.is.tue.mpg.de/sintel/MPI-Sintel-complete.zip
FT_URL=https://lmb.informatik.uni-freiburg.de/data/SceneFlowDatasets_CVPR16/Release_april16/data/FlyingThings3D

fetch() {  # fetch <url> <file>
  # SKIP_FETCH=1: the archive was already assembled by download_flow_chunked.sh
  if [[ "${SKIP_FETCH:-0}" == "1" && -s "$2" ]]; then echo "[$(date +%T)] using existing $2"; return 0; fi
  echo "[$(date +%T)] downloading $1"
  wget -c --tries=20 --waitretry=30 --progress=dot:giga -O "$2" "$1"
}

case "${PART}" in
  sintel)
    D=${ROOT}/MPI-Sintel
    mkdir -p "${D}" && cd "${D}"
    fetch "${SINTEL_URL}" MPI-Sintel-complete.zip
    unzip -q -o MPI-Sintel-complete.zip
    for d in training/clean training/final training/flow test/clean; do
      [[ -d "${d}" ]] || { echo "missing ${D}/${d} after unzip"; exit 1; }
    done
    rm MPI-Sintel-complete.zip
    ;;
  ft_clean|ft_final)
    P=${PART#ft_}
    D=${ROOT}/sceneflow/FlyingThings3D
    mkdir -p "${D}" && cd "${D}"
    fetch "${FT_URL}/raw_data/flyingthings3d__frames_${P}pass.tar" "frames_${P}pass.tar"
    # only the left camera is used by FlyingThings('train_allpass')
    tar -xf "frames_${P}pass.tar" --wildcards '*/left/*'
    [[ -d "frames_${P}pass/TRAIN" && -d "frames_${P}pass/TEST" ]] || { echo "unexpected layout in ${D}/frames_${P}pass"; exit 1; }
    rm "frames_${P}pass.tar"
    ;;
  ft_flow)
    D=${ROOT}/sceneflow/FlyingThings3D
    mkdir -p "${D}" && cd "${D}"
    fetch "${FT_URL}/derived_data/flyingthings3d__optical_flow.tar.bz2" optical_flow.tar.bz2
    # parallel bzip2 if the node has it (plain bzip2 on 311 GB takes many hours)
    BZ=bzip2
    command -v pbzip2 >/dev/null && BZ="pbzip2 -p${SLURM_CPUS_PER_TASK:-8}"
    command -v lbzip2 >/dev/null && BZ="lbzip2 -n ${SLURM_CPUS_PER_TASK:-8}"
    echo "[$(date +%T)] unpacking with: ${BZ}"
    # TRAIN and TEST, into_future and into_past, left camera only
    ${BZ} -dc optical_flow.tar.bz2 | tar -xf - --wildcards '*/left/*'
    [[ -d optical_flow/TRAIN && -d optical_flow/TEST ]] || { echo "unexpected layout in ${D}/optical_flow"; exit 1; }
    rm optical_flow.tar.bz2
    ;;
  *)
    echo "unknown part '${PART}'"; exit 1 ;;
esac

echo "[$(date +%T)] done: ${PART}"
du -sh "${D}"
