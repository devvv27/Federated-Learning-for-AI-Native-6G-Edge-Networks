import argparse
import asyncio
import csv
import hashlib
import json
import subprocess
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import websockets


ROOT = Path(__file__).resolve().parent
STATE = ROOT / "hafi_fl_results" / "dashboard_state.json"
RESULTS = ROOT / "hafi_fl_results"
CLIENTS = set()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, fmt, *args):
        return


def _read_json(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _summary_rows():
    path = RESULTS / "homogeneous_final_summary.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:100]


def _enrich_state(state):
    experiment = _read_json(RESULTS / "experiment_manifest.json")
    rl_manifest = _read_json(RESULTS / "rl_selector_manifest.json")
    state["schema_version"] = max(int(state.get("schema_version", 1)), 2)
    state["experiment"] = {
        "config": experiment.get("cfg", state.get("simulation", {}).get("cfg", {})),
        "datasets": experiment.get("datasets", state.get("simulation", {}).get("datasets", {})),
        "seeds": {
            "final": experiment.get("final_seeds", []),
            "sweep": experiment.get("sweep_seeds", []),
            "rl_eval": rl_manifest.get("eval_seeds", []),
        },
        "enabled_experiments": experiment.get("enabled_experiments", {}),
    }
    selector_names = [
        "LinUCB", "ThompsonLinear", "Random", "PowerOfChoice",
        "Oort", "FedCS", "UCB1NoContext", "LinUCBShuffled",
    ]
    state["policy"] = {
        "runtime": "notebook_trace_replay",
        "active_regime": rl_manifest.get("frozen_regime"),
        "selectors": selector_names,
        "trained_weights": False,
        "note": "The browser replays exported notebook traces; selector weights are not executed in JavaScript.",
        "manifest": rl_manifest,
    }
    state["evaluation"] = {
        "homogeneous_final_summary": _summary_rows(),
        "report_files": sorted(
            path.name for path in RESULTS.glob("*.csv")
            if path.name in {
                "homogeneous_final_summary.csv", "rl_selector_summary.csv",
                "rl_selector_paired_deltas.csv", "report_facing_metrics.csv",
                "network_stress_sweep.csv", "dropout_sweep.csv",
            }
        ),
    }
    digest_source = json.dumps(
        {"simulation": state.get("simulation", {}), "experiment": state["experiment"],
         "policy": state["policy"]["manifest"]},
        sort_keys=True,
    ).encode("utf-8")
    state["run_id"] = hashlib.sha256(digest_source).hexdigest()[:16]
    return state


def read_state():
    if not STATE.exists():
        return {"schema_version": 1, "status": "waiting", "message": "Run the notebook first."}
    return _enrich_state(json.loads(STATE.read_text(encoding="utf-8")))


async def websocket_handler(websocket):
    CLIENTS.add(websocket)
    try:
        await websocket.send(json.dumps(read_state()))
        await websocket.wait_closed()
    finally:
        CLIENTS.discard(websocket)


async def watcher():
    previous_mtime = None
    while True:
        try:
            mtime = STATE.stat().st_mtime_ns if STATE.exists() else None
            if mtime != previous_mtime:
                previous_mtime = mtime
                if CLIENTS:
                    message = json.dumps(read_state())
                    await asyncio.gather(
                        *(client.send(message) for client in tuple(CLIENTS)),
                        return_exceptions=True,
                    )
        except (OSError, json.JSONDecodeError):
            pass
        await asyncio.sleep(1)


def run_notebook(notebook):
    output = notebook.with_name(notebook.stem + "_local_results.ipynb")
    command = [
        "jupyter", "nbconvert", "--to", "notebook", "--execute",
        str(notebook), "--output", str(output.name),
        "--output-dir", str(notebook.parent),
        "--ExecutePreprocessor.timeout=600",
        "--ExecutePreprocessor.allow_errors=False",
    ]
    subprocess.run(command, cwd=notebook.parent, check=True)


def main():
    parser = argparse.ArgumentParser(description="Live HAFI-FL dashboard bridge")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ws-port", type=int, default=8766)
    parser.add_argument("--run-notebook", action="store_true")
    args = parser.parse_args()

    if args.run_notebook:
        run_notebook(ROOT / "hafi_fl_rl_client_selection.ipynb")

    http = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()

    async def serve():
        async with websockets.serve(websocket_handler, "127.0.0.1", args.ws_port):
            await watcher()

    print(f"Dashboard: http://127.0.0.1:{args.port}/fl_network_simulator.html")
    print(f"WebSocket: ws://127.0.0.1:{args.ws_port}")
    asyncio.run(serve())


if __name__ == "__main__":
    main()
