#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/run_examples.sh <dataset> [da_method] [query_strategy] [gpu]
#
# Datasets:
#   digits, domainnet, officehome, office31, accident
#
# DA methods demonstrated in the paper:
#   mme, dann
#
# Query strategies:
#   random, entropy, margin, coreset, leastConfidence,
#   BADGE, AADA, CLUE, LAS, MHP
#
# Examples with command-line overrides:
#   bash scripts/run_examples.sh office31 mme entropy 0
#   bash scripts/run_examples.sh office31 dann CLUE 1

if [[ $# -lt 1 || $# -gt 4 ]]; then
  echo "Usage: bash scripts/run_examples.sh <dataset> [da_method] [query_strategy] [gpu]" >&2
  exit 2
fi

dataset="$1"
da_method="${2:-mme}"
query_strategy="${3:-random}"
gpu="${4:-0}"

case "$dataset" in
  digits)
    config="configs/digits.yaml"
    log_dir="log/digits"
    ;;
  domainnet)
    config="configs/domainnet.yaml"
    log_dir="log/domainnet"
    ;;
  officehome)
    config="configs/officehome_RSUT.yaml"
    log_dir="log/officehome_RSUT"
    ;;
  office31)
    config="configs/office31.yaml"
    log_dir="log/office31"
    ;;
  accident)
    config="configs/accident.yaml"
    log_dir="log/accident"
    ;;
  *)
    echo "Unknown dataset: $dataset" >&2
    echo "Choose from: digits, domainnet, officehome, office31, accident" >&2
    exit 2
    ;;
esac

case "$da_method" in
  mme|dann) ;;
  *)
    echo "Unsupported DA method: $da_method (choose mme or dann)" >&2
    exit 2
    ;;
esac

case "$query_strategy" in
  random|entropy|margin|coreset|leastConfidence|BADGE|AADA|CLUE|LAS|MHP) ;;
  *)
    echo "Unsupported query strategy: $query_strategy" >&2
    exit 2
    ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
cd "$repo_root"

python main.py \
  --cfg "$config" \
  --gpu "$gpu" \
  --log "$log_dir" \
  ADA.DA "$da_method" \
  ADA.AL "$query_strategy"
