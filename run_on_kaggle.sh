#!/usr/bin/env bash
# Run a notebook folder on Kaggle and download the results.
#
#   bash run_on_kaggle.sh Worklet          # push, wait, download
#   bash run_on_kaggle.sh RL --no-push     # just wait for the current run and download
#
# The folder must contain kernel-metadata.json (private, CPU, 4 datasets attached).
# Results land in <folder>/kaggle_output/ (executed notebook + hafi_fl_results/).
# Needs the Kaggle token in ~/.kaggle/access_token.
set -euo pipefail

folder="${1:?usage: run_on_kaggle.sh <Worklet|RL> [--no-push]}"
cd "$(dirname "$0")"
kernel=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['id'])" "$folder/kernel-metadata.json")

if [[ "${2:-}" != "--no-push" ]]; then
  kaggle kernels push -p "$folder"
fi

echo "Waiting for $kernel ..."
while true; do
  status=$(kaggle kernels status "$kernel" 2>&1 | tail -1)
  echo "$(date '+%H:%M') $status"
  case "$status" in
    *RUNNING*|*QUEUED*) sleep 300 ;;
    *) break ;;
  esac
done

out="$folder/kaggle_output"
rm -rf "$out.tmp" && mkdir -p "$out.tmp"
kaggle kernels output "$kernel" -p "$out.tmp" -o
rm -rf "$out" && mv "$out.tmp" "$out"
echo "Final status: $status"
echo "Downloaded to $out:"
ls "$out"
