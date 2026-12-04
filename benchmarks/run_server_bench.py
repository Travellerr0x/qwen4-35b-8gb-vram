"""
Automated single-config server launcher + benchmark runner + telemetry collector.
Starts an inference server, waits for /health, runs bench_suite.py, records
startup time, VRAM/RAM usage, and engine logs, then cleanly terminates the server.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error


def get_mem_snapshot(pid: int | None = None) -> dict:
    snap = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        snap["vram_used_mb"] = int(float(parts[0]))
        snap["vram_free_mb"] = int(float(parts[1]))
        snap["vram_total_mb"] = int(float(parts[2]))
        snap["gpu_temp_c"] = int(float(parts[4]))
    except Exception:
        pass
    try:
        ps_cmd = (
            "$os = Get-CimInstance Win32_OperatingSystem; "
            "Write-Output ($os.FreePhysicalMemory); "
        )
        if pid:
            ps_cmd += f"$p = Get-Process -Id {pid} -ErrorAction SilentlyContinue; if ($p) {{ Write-Output ($p.WorkingSet64) }} else {{ Write-Output 0 }}"
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True, timeout=5).strip().splitlines()
        snap["sys_free_ram_mb"] = int(int(out[0]) / 1024)
        if pid and len(out) > 1:
            snap["proc_ram_mb"] = int(int(out[1]) / (1024 * 1024))
    except Exception:
        pass
    return snap


def wait_health(port: int, proc: subprocess.Popen, timeout_s: int = 240) -> tuple[bool, float]:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, time.perf_counter() - t0
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    if "loading" not in body.lower() or '"status":"ok"' in body.lower().replace(" ", ""):
                        return True, time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    return False, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--model-id", default="qwen4-35b-a3b")
    ap.add_argument("--tests", default="code_gen,prose_explain,json_structured")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--startup-timeout", type=int, default=240)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: missing server command after --", file=sys.stderr)
        sys.exit(2)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f"{args.name}.server.log")
    res_path = os.path.join(args.out_dir, f"{args.name}.bench.json")

    print(f"=== [{args.name}] Starting server ===", flush=True)
    print("CMD:", " ".join(cmd), flush=True)

    log_f = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        ok, load_s = wait_health(args.port, proc, timeout_s=args.startup_timeout)
        if not ok:
            print(f"[{args.name}] Server FAILED to become healthy after {load_s:.1f}s (rc={proc.poll()})", flush=True)
            log_f.flush()
            with open(log_path, "r", encoding="utf-8", errors="replace") as rf:
                tail = rf.read()[-3000:]
            print("--- SERVER LOG TAIL ---\n" + tail, flush=True)
            sys.exit(1)

        mem_idle = get_mem_snapshot(proc.pid)
        print(f"[{args.name}] Server READY in {load_s:.1f}s | {mem_idle}", flush=True)

        # Query /v1/models to discover actual model id if needed
        model_id = args.model_id
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=5) as resp:
                md = json.loads(resp.read().decode("utf-8"))
                if md.get("data"):
                    model_id = md["data"][0]["id"]
        except Exception:
            pass

        bench_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_suite.py")
        bcmd = [
            sys.executable, bench_script,
            "--url", f"http://127.0.0.1:{args.port}",
            "--model", model_id,
            "--tests", args.tests,
            "--warmup",
            "--out", res_path,
        ]
        if args.thinking:
            bcmd.append("--thinking")

        bproc = subprocess.run(bcmd)
        mem_post = get_mem_snapshot(proc.pid)
        print(f"[{args.name}] Post-bench memory: {mem_post}", flush=True)

        if os.path.exists(res_path):
            with open(res_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["name"] = args.name
            data["cmd"] = cmd
            data["load_s"] = round(load_s, 2)
            data["mem_idle"] = mem_idle
            data["mem_post"] = mem_post
            with open(res_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        sys.exit(bproc.returncode)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_f.close()


if __name__ == "__main__":
    main()
