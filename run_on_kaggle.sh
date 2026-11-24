#!/usr/bin/env bash
# Run a notebook folder on Kaggle and download the results.
#
#   bash run_on_kaggle.sh Worklet                           # push, wait, download
#   bash run_on_kaggle.sh RL/client_selection --no-push     # just wait for the current run and download
#   bash run_on_kaggle.sh RL/communication/compression
#
# The folder must contain kernel-metadata.json (private, CPU, 4 datasets attached).
# Results land in <folder>/results/ (run.log + CSVs + plots/).
# Needs the Kaggle token in ~/.kaggle/access_token.
set -euo pipefail

folder="${1:?usage: run_on_kaggle.sh <Worklet|RL/client_selection|RL/communication/<part>> [--no-push]}"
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

out="$folder/results"
tmp="$out.tmp"
rm -rf "$tmp" && mkdir -p "$tmp"
kaggle kernels output "$kernel" -p "$tmp" -o
# Flatten: Kaggle gives <name>.log + hafi_fl_results/; keep run.log + results side by side.
for f in "$tmp"/*.log; do [[ -e "$f" ]] && mv "$f" "$tmp/run.log"; done
if [[ -d "$tmp/hafi_fl_results" ]]; then
  mv "$tmp"/hafi_fl_results/* "$tmp"/ && rmdir "$tmp/hafi_fl_results"
fi
rm -rf "$out" && mv "$tmp" "$out"
echo "Final status: $status"
echo "Downloaded to $out:"
ls "$out"
