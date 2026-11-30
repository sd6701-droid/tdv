#!/bin/bash
# ---------------------------------------------------------------------------
# Download the FlyingThings3D archives in parallel byte-range chunks (one Slurm
# array task per chunk), then stitch the chunks together and unpack.
#
# Run ONCE on the login node:
#   bash download_flow_chunked.sh submit <datasets_root> [partition]
#
# It submits 18 chunk jobs (frames_cleanpass x3, frames_finalpass x3,
# optical_flow x12) plus one "finish" job per archive that starts only when all
# of its chunks succeeded, concatenates them in order, and unpacks via
# download_flow_datasets.sh. Chunks resume, so failed tasks can be resubmitted
# by running the same submit command again (finished chunks are skipped).
#
# Result: <root>/sceneflow/FlyingThings3D/{frames_cleanpass,frames_finalpass,optical_flow}
# Logs  : <root>/flowdl_logs/
# ---------------------------------------------------------------------------
set -euo pipefail

FT_URL=https://lmb.informatik.uni-freiburg.de/data/SceneFlowDatasets_CVPR16/Release_april16/data/FlyingThings3D

part_info() {  # sets URL, FILE, NCHUNK for a part
  case "$1" in
    ft_clean) URL=${FT_URL}/raw_data/flyingthings3d__frames_cleanpass.tar;     FILE=frames_cleanpass.tar; NCHUNK=3 ;;
    ft_final) URL=${FT_URL}/raw_data/flyingthings3d__frames_finalpass.tar;     FILE=frames_finalpass.tar; NCHUNK=3 ;;
    ft_flow)  URL=${FT_URL}/derived_data/flyingthings3d__optical_flow.tar.bz2; FILE=optical_flow.tar.bz2; NCHUNK=12 ;;
    *) echo "unknown part '$1'"; exit 1 ;;
  esac
}

remote_size() {
  curl -sIL "$1" | awk 'tolower($1)=="content-length:"{v=$2} END{print v}' | tr -d '\r'
}

MODE="${1:?usage: download_flow_chunked.sh submit <datasets_root> [partition]}"

case "${MODE}" in
  submit)
    ROOT=$(readlink -f "${2:?datasets root}")
    PARTITION="${3:-cpu_medium}"
    SELF=$(readlink -f "$0")
    LOGS=${ROOT}/flowdl_logs
    mkdir -p "${LOGS}" "${ROOT}/sceneflow/FlyingThings3D"
    for p in ft_clean ft_final ft_flow; do
      part_info "$p"
      code=$(curl -s -o /dev/null -r 0-9 -w '%{http_code}' "${URL}")
      [[ "${code}" == "206" ]] || { echo "server does not honour byte ranges for ${URL} (HTTP ${code}) - aborting"; exit 1; }
      jid=$(sbatch --parsable -p "${PARTITION}" --array=0-$((NCHUNK - 1)) --job-name="dl_${p}" \
              --cpus-per-task=1 --mem=2G --time=24:00:00 --output="${LOGS}/%x_%a.log" \
              "${SELF}" chunk "$p" "${ROOT}")
      fid=$(sbatch --parsable -p "${PARTITION}" --dependency="afterok:${jid}" --job-name="fin_${p}" \
              --cpus-per-task=8 --mem=16G --time=48:00:00 --output="${LOGS}/%x.log" \
              "${SELF}" finish "$p" "${ROOT}" "$(dirname "${SELF}")")
      echo "${p}: ${NCHUNK} chunk tasks = job ${jid}, finish = job ${fid}"
    done
    ;;

  chunk)
    p="$2"; ROOT="$3"; i="${SLURM_ARRAY_TASK_ID:?run through sbatch --array}"
    part_info "$p"
    cd "${ROOT}/sceneflow/FlyingThings3D"
    size=$(remote_size "${URL}")
    [[ "${size}" =~ ^[0-9]+$ ]] || { echo "could not read size of ${URL}"; exit 1; }
    chunk=$(( (size + NCHUNK - 1) / NCHUNK ))
    start=$(( i * chunk ))
    end=$(( start + chunk - 1 )); (( end > size - 1 )) && end=$(( size - 1 ))
    len=$(( end - start + 1 ))
    f=$(printf '%s.part%02d' "${FILE}" "$i")
    echo "[$(date +%T)] ${f}: bytes ${start}-${end} (${len}) of ${size}"
    for try in $(seq 1 40); do
      have=$(stat -c %s "$f" 2>/dev/null || echo 0)
      (( have > len )) && { echo "${f} is larger than expected - deleting and restarting"; rm -f "$f"; have=0; }
      (( have == len )) && break
      echo "[$(date +%T)] try ${try}: have ${have}/${len}"
      curl -fsS --connect-timeout 60 --speed-time 120 --speed-limit 1000 \
           -r "$(( start + have ))-${end}" "${URL}" >> "$f" || sleep 30
    done
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    (( have == len )) || { echo "${f} incomplete: ${have}/${len}"; exit 1; }
    echo "[$(date +%T)] done ${f}"
    ;;

  finish)
    p="$2"; ROOT="$3"; DIR="$4"
    part_info "$p"
    cd "${ROOT}/sceneflow/FlyingThings3D"
    size=$(remote_size "${URL}")
    if [[ ! -s "${FILE}" || "$(stat -c %s "${FILE}")" != "${size}" ]]; then
      total=0
      for i in $(seq 0 $((NCHUNK - 1))); do
        f=$(printf '%s.part%02d' "${FILE}" "$i")
        [[ -f "$f" ]] || { echo "missing ${f}"; exit 1; }
        total=$(( total + $(stat -c %s "$f") ))
      done
      [[ "${total}" == "${size}" ]] || { echo "chunks add up to ${total}, expected ${size}"; exit 1; }
      echo "[$(date +%T)] stitching ${NCHUNK} chunks -> ${FILE}"
      rm -f "${FILE}"
      for i in $(seq 0 $((NCHUNK - 1))); do
        f=$(printf '%s.part%02d' "${FILE}" "$i")
        cat "$f" >> "${FILE}" && rm "$f"      # free each chunk as soon as it is appended
      done
    fi
    [[ "$(stat -c %s "${FILE}")" == "${size}" ]] || { echo "${FILE} has the wrong size"; exit 1; }
    SKIP_FETCH=1 bash "${DIR}/download_flow_datasets.sh" "$p" "${ROOT}"
    ;;

  *) echo "unknown mode '${MODE}'"; exit 1 ;;
esac
