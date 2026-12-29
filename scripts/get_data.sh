#!/usr/bin/env bash
# EC-FUNSD (CC BY 4.0, built on FUNSD) from its official repository.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
[ -d data/ROOR-Datasets ] || git clone --depth 1 https://github.com/chongzhangFDU/ROOR-Datasets.git data/ROOR-Datasets
