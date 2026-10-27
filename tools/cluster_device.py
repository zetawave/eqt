"""Run one model split across devices from the command line: eqt-node on each node, eqt-bench on the coordinator.

Every device runs as the Equity app's user (run-as), so models in the app's private storage are used in place. The
coordinator pairs with each node through its one-time offer, then decodes the request with the given layer windows;
the result and the nodes' logs are written to --output. A reference run on the coordinator alone is optional.

Example (S24+ coordinates, S10 serves the last 8 layers):
  python tools/cluster_device.py --coordinator R5CWC2515LJ --node RF8M31GPHAL:40:48 \\
      --model files/models/qwen3.8-flash-next-ud-q2kxl/Qwen3.8-Flash-Next-UD-Q2_K_XL.gguf \\
      --request configs/flash-next-stream-request.json --output results/local/cluster-s24-s10
A PC node is started separately (eqt-node --uri-file FILE); pass it as --pc-node FILE:BEGIN:END.

Expert parallelism instead of layer windows: the coordinator runs every layer and each helper computes its share of
every decoded row's experts. --expert-pc FILE:SHARE names a running eqt-node, --expert-node SERIAL:SHARE a phone.
"""

import argparse
import json
from pathlib import Path
import subprocess
import time

from device import adb
from runner import REMOTE, Runner

PACKAGE = "org.equity.app"
NODE_PORT = 47823


def app_shell(serial, command, check=True):
    if "'" in command:
        raise ValueError("App commands cannot contain single quotes")
    return adb("shell", f"run-as {PACKAGE} sh -c '{command}'", serial=serial, check=check)


def model_sha(serial, model):
    marker = app_shell(serial, f"cat {model}.sha256", check=False).stdout.split()
    if not marker or len(marker[0]) != 64:
        raise RuntimeError(f"{serial}: {model} has no SHA-256 marker")
    return marker[0]


def start_node(serial, model, name, threads):
    """Starts eqt-node in the background as the app user; returns its offer URI."""
    runner = Runner("android", serial=serial, run_as=PACKAGE)
    app_shell(serial, "pkill -f eqt-node", check=False)  # a running node keeps its binary busy
    time.sleep(0.5)
    runner.stage(["eqt-node"])
    sha = model_sha(serial, model)
    pack = model.removesuffix(".gguf") + ".eqtpack"
    has_pack = app_shell(serial, f"test -f {pack} && echo yes", check=False).stdout.strip() == "yes"
    app_shell(serial, "pkill -f eqt-node; rm -f files/bench/node-uri.txt", check=False)
    path = model if model.startswith("/") else f"../../{model}"
    pack_arg = f" --pack ../../{pack}" if has_pack else ""
    command = (f"cd files/bench && LD_LIBRARY_PATH=. nohup ./eqt-node --model {path} --sha256 {sha}{pack_arg} "
               f"--state node-state --name {name} --port {NODE_PORT} --threads {threads} "
               f"--uri-file node-uri.txt > node.log 2>&1 < /dev/null &")
    # Detached from adb's session: with an inherited stdin, adb shell waits for the node to exit.
    subprocess.Popen(["adb", "-s", serial, "shell", f"run-as {PACKAGE} sh -c '{command}'"],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        uri = app_shell(serial, "cat files/bench/node-uri.txt", check=False).stdout.strip()
        if uri.startswith("equity-node://"):
            return uri, sha
        time.sleep(0.2)
    raise RuntimeError(f"{serial}: eqt-node did not start: " + app_shell(serial, "cat files/bench/node.log", check=False).stdout[-2000:])


def stop_node(serial, output):
    log = app_shell(serial, "cat files/bench/node.log", check=False).stdout
    (output / f"node-{serial}.log").write_text(log, encoding="utf-8")
    app_shell(serial, "pkill -f eqt-node", check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coordinator", required=True, help="ADB serial of the coordinating phone")
    parser.add_argument("--node", action="append", default=[], help="SERIAL:BEGIN:END of a phone node (in layer order)")
    parser.add_argument("--node-model", help="Model path on the nodes (default: --model)")
    parser.add_argument("--pc-node", action="append", default=[], help="URI_FILE:BEGIN:END of a running eqt-node")
    parser.add_argument("--expert-pc", action="append", default=[], help="URI_FILE:SHARE of a running eqt-node")
    parser.add_argument("--expert-node", action="append", default=[], help="SERIAL:SHARE of a phone helper")
    parser.add_argument("--model", required=True, help="App-relative model path on the coordinator")
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--node-threads", type=int, default=4)
    parser.add_argument("--reference", action="store_true", help="Also run the request on the coordinator alone")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--node-cache-mib", type=int, help="Expert cache cap on the nodes (default 3072)")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    if args.max_tokens:
        request["max_tokens"] = args.max_tokens
    # Android 15+ blocks the network of an app's user while the app is in the background; run-as tools share that
    # user, so Equity is brought to the foreground (the app itself holds a foreground service while it serves).
    for serial in [args.coordinator] + [spec.split(":")[0] for spec in args.node + args.expert_node]:
        adb("shell", "am", "start", "-n", f"{PACKAGE}/.MainActivity", serial=serial, check=False)
    coordinator = Runner("android", serial=args.coordinator, run_as=PACKAGE)
    hashes = coordinator.stage(["eqt-bench"])
    sha = model_sha(args.coordinator, args.model)
    pack = args.model.removesuffix(".gguf") + ".eqtpack"
    if app_shell(args.coordinator, f"test -f {pack} && echo yes", check=False).stdout.strip() == "yes":
        request["load"]["expert_pack"] = f"../../{pack}"

    stages, helpers, started = [], [], []
    try:
        for spec in args.expert_node:
            serial, share = spec.split(":")
            uri, node_sha = start_node(serial, args.node_model or args.model, f"Node-{serial[-4:]}", args.node_threads)
            if node_sha != sha:
                raise RuntimeError(f"{serial} holds another model ({node_sha})")
            started.append(serial)
            helpers.append({"pair_uri": uri, "share": float(share), "device": serial})
        for spec in args.expert_pc:
            path, share = spec.rsplit(":", 1)
            helpers.append({"pair_uri": Path(path).read_text(encoding="utf-8").strip(), "share": float(share), "device": "pc"})
        if helpers and (args.node or args.pc_node):
            raise ValueError("Use layer windows or expert parallelism, not both")
        for spec in args.node:
            serial, begin, end = spec.split(":")
            uri, node_sha = start_node(serial, args.node_model or args.model, f"Node-{serial[-4:]}", args.node_threads)
            if node_sha != sha:
                raise RuntimeError(f"{serial} holds another model ({node_sha})")
            started.append(serial)
            stages.append({"pair_uri": uri, "window": [int(begin), int(end)], "device": serial})
        for spec in args.pc_node:
            path, begin, end = spec.rsplit(":", 2)
            stages.append({"pair_uri": Path(path).read_text(encoding="utf-8").strip(), "window": [int(begin), int(end)],
                           "device": "pc"})
        stages.sort(key=lambda stage: stage["window"][0])
        record = {"request": args.request, "model_sha256": sha, "stages": [
            {"device": s["device"], "window": s["window"]} for s in stages],
            "experts": [{"device": h["device"], "share": h["share"]} for h in helpers], "artifacts": hashes}
        if args.reference:
            started_at = time.time()
            record["reference"] = coordinator.run("eqt-bench", args.model, request, output)[1]
            record["reference_wall_s"] = time.time() - started_at
        clustered = json.loads(json.dumps(request))
        # Nodes load with the coordinator's tuning; their memory, threads and paths are their own.
        tuning = {k: v for k, v in request["load"].items() if k not in (
            "expert_pack", "expert_cache_mib", "memory_budget_mib", "threads", "mmap", "expert_streaming", "kv_file_dir")}
        if args.node_cache_mib:
            tuning["max_cache_mib"] = args.node_cache_mib
        clustered["cluster"] = {"state": "coordinator-state", "name": "Coordinator", "model_sha256": sha,
                                "node_options": tuning}
        if helpers:
            clustered["cluster"]["experts"] = [{"pair_uri": h["pair_uri"], "share": h["share"]} for h in helpers]
        else:
            clustered["cluster"]["stages"] = [{"pair_uri": s["pair_uri"], "window": s["window"]} for s in stages]
        started_at = time.time()
        run, result = coordinator.run("eqt-bench", args.model, clustered, output, check=False)
        record["cluster_wall_s"] = time.time() - started_at
        record["cluster_returncode"] = run.returncode
        record["cluster_stderr_tail"] = run.stderr[-4000:]
        record["cluster"] = result
        if record.get("reference") and result:
            ref, got = record["reference"], result
            record["comparison"] = {
                "token_ids_equal": ref.get("token_ids") == got.get("token_ids"),
                "tokens_compared": min(len(ref.get("token_ids", [])), len(got.get("token_ids", []))),
                "first_divergence": next((i for i, (a, b) in enumerate(zip(ref["token_ids"], got["token_ids"])) if a != b), None),
                "reference_decode_tps": ref.get("decode_tokens_per_second"),
                "cluster_decode_tps": got.get("decode_tokens_per_second"),
            }
        (output / "cluster-run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps({k: record[k] for k in ("stages", "experts", "cluster_returncode") if k in record}, indent=1))
        if result:
            print("cluster decode tok/s:", result.get("decode_tokens_per_second"), "text:", result.get("text", "")[:200])
            print(json.dumps(result.get("cluster") or result.get("expert_parallel"), indent=1)[:3000])
        if record.get("comparison"):
            print(json.dumps(record["comparison"], indent=1))
        if run.returncode != 0:
            print(run.stderr[-3000:])
    finally:
        for serial in started:
            stop_node(serial, output)


if __name__ == "__main__":
    main()
