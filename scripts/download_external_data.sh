#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="${REPO_ROOT}/experiments/acl2027-4pt-experiments/external_data"
mkdir -p "${EXT_DIR}/retacred"

if [ ! -d "${EXT_DIR}/tacrev/.git" ]; then
  echo "[1/2] Cloning DFKI-NLP/tacrev (MIT, 49-model predictions + TACREV patches)..."
  git clone --depth 1 https://github.com/DFKI-NLP/tacrev.git "${EXT_DIR}/tacrev"
else
  echo "[1/2] DFKI-NLP/tacrev already present."
fi

echo "[2/2] Downloading gstoica27/Re-TACRED ID-to-label patches (test & dev)..."
for f in apply_patch.py test_id2label.json dev_id2label.json; do
  curl -fsSL -H "Accept: application/vnd.github.v3.raw"     -o "${EXT_DIR}/retacred/${f}"     "https://api.github.com/repos/gstoica27/Re-TACRED/contents/Re-TACRED/${f}"
done

echo "Done! Run: python experiments/acl2027-4pt-experiments/exp5_tacred_preregistered.py --audit-only"
