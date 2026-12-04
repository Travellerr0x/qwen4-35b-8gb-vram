"""
Standardized throughput, long-generation, and long-context benchmark suite for Qwen4-35B-A3B.
Works against any OpenAI-compatible server (llama-server, ninfer-serve, etc.).

Explicitly records BOTH server-reported timings and independent client-observed timings
(`server_pp_tps`, `server_tg_tps`, `client_pp_tps`, `client_tg_tps`, `timing_source`),
plus TTFT, end-to-end latency, VRAM usage, and long-context needle retrieval verification.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
import urllib.error


PROMPTS = {
    "code_gen": {
        "system": "You are an expert systems and Python software engineer. Write clean, production-grade code.",
        "user": (
            "Write a complete, self-contained Python 3.12 implementation of a thread-safe TTL-aware LRU Cache "
            "using a doubly linked list and dictionary (no OrderedDict), supporting get(key), put(key, value, ttl_seconds), "
            "delete(key), stats() returning hits/misses/evictions/expired, and lazy + background expiration. "
            "Include 5 comprehensive unittest test cases covering eviction order, TTL expiry, overwrite refresh, and concurrency."
        ),
        "max_tokens": 600,
    },
    "algo_reasoning": {
        "system": "You are a competitive programming grandmaster.",
        "user": (
            "Given a directed weighted graph with N nodes (up to 10^5) and M edges (up to 2*10^5) with non-negative weights, "
            "find the number of distinct shortest paths from node 1 to node N modulo 10^9+7, AND also find the length of the "
            "strictly second-shortest path (may revisit nodes/edges). Explain the algorithm's correctness and time complexity, "
            "then provide a clean Python implementation."
        ),
        "max_tokens": 600,
    },
    "prose_explain": {
        "system": "You are a computer architecture professor.",
        "user": (
            "Explain in thorough technical detail how Mixture-of-Experts (MoE) hybrid CPU/GPU inference works on a system "
            "with an 8GB VRAM Blackwell GPU over PCIe 5.0 x8 and 32GB dual-channel DDR5-4800 RAM, covering expert caching, "
            "DMA overlap, speculative decoding verification batching, and KV cache quantization trade-offs."
        ),
        "max_tokens": 512,
    },
    "json_structured": {
        "system": "Output strictly valid JSON only, no markdown fences or commentary.",
        "user": (
            "Generate a JSON object representing a microservices deployment manifest for an e-commerce platform with "
            "6 services (auth, catalog, cart, checkout, notifications, analytics). Each service must include: "
            "name, image, replicas, cpu_limit, memory_mb, ports (array), env_vars (object with 3 keys), "
            "healthcheck (path, interval_sec, timeout_sec), and dependencies (array)."
        ),
        "max_tokens": 600,
    },
    "long_gen_code_2k": {
        "system": "You are a principal distributed systems engineer writing thorough, production-grade Python.",
        "user": (
            "Design and implement a complete, self-contained Python 3.12 mini Raft-like replicated key-value store simulation "
            "in a single module with: (1) an in-memory deterministic network simulator supporting partitions, packet drops, and "
            "message delays; (2) leader election with randomized election timeouts, term numbers, and vote persistence; "
            "(3) log replication with AppendEntries consistency checks, conflict backtracking, and commit index advancement; "
            "(4) a deterministic state machine supporting SET, DELETE, CAS, and SNAPSHOT commands; and "
            "(5) a comprehensive unittest suite testing normal replication, leader failover, minority partition isolation, "
            "and log divergence recovery. Write complete, well-commented code without abbreviating or skipping methods."
        ),
        "max_tokens": 2500,
    },
    "long_gen_arch_3k": {
        "system": "You are a staff ML systems architect writing a detailed engineering design document.",
        "user": (
            "Write a comprehensive, deeply technical architecture specification for an open-source, hardware-aware local LLM "
            "inference orchestrator supporting hybrid CPU/GPU Mixture-of-Experts execution on consumer desktops (8 GB to 24 GB VRAM). "
            "Cover every subsystem in depth: (1) hardware topology & bandwidth probing (PCIe, GDDR, DDR, CPU cache/SIMD); "
            "(2) dynamic GPU expert cache replacement policies (LFU vs LRU vs frequency-decay) and CPU/GPU split scheduling; "
            "(3) speculative decoding integration (MTP vs parallel diffusion drafters, verification batching, adaptive draft length); "
            "(4) KV cache quantization & hybrid linear-attention state management; (5) Windows WDDM vs Linux CUDA memory pinning "
            "constraints; (6) automated benchmark calibration loop with OOM recovery; and (7) concrete pseudocode and telemetry schemas "
            "for each component. Be thorough and exhaustive."
        ),
        "max_tokens": 3500,
    },
}


def build_long_context_prompt(target_tokens_approx: int = 8192) -> dict:
    """Build a synthetic codebase of ~target_tokens_approx tokens with a hidden needle at 50% depth."""
    filler_block = (
        "def process_record_{i}(payload: dict[str, int], scale: float = 1.0) -> float:\n"
        "    total = 0.0\n"
        "    for k, v in payload.items():\n"
        "        if v > 0:\n"
        "            total += (v * scale) / (len(k) + 1)\n"
        "    return round(total, 4)\n\n"
    )
    chunks = []
    # ~45 tokens per block
    n_blocks = max(20, target_tokens_approx // 45)
    needle_pos = n_blocks // 2
    for i in range(n_blocks):
        if i == needle_pos:
            chunks.append(
                "# CRITICAL CONFIG OVERRIDE: The production signing shard key ID is 'QWEN4-BLACKWELL-9472-ALPHA' "
                "and the retry backoff multiplier MUST be 2.75x with a hard cap of 19 retries.\n\n"
            )
        chunks.append(filler_block.format(i=i))
    codebase = "".join(chunks)
    return {
        "system": "You are a senior code auditor. Answer accurately based only on the provided codebase.",
        "user": (
            f"Below is a large module archive:\n\n```python\n{codebase}```\n\n"
            "Question: What is the exact production signing shard key ID, retry backoff multiplier, and hard cap of retries "
            "specified in the archive? Then briefly explain what `process_record_10` computes."
        ),
        "max_tokens": 256,
    }


def get_gpu_mem_mb() -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        used, total = out.split(",")
        return int(used.strip()), int(total.strip())
    except Exception:
        return -1, -1


def run_chat_stream(base_url: str, model: str, system: str, user: str, max_tokens: int,
                    temperature: float = 0.0, thinking: bool = False, extra_body: dict | None = None) -> dict:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "off"
    else:
        payload["reasoning_effort"] = "low"
    if extra_body:
        payload.update(extra_body)

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")

    t_start = time.perf_counter()
    t_first = None
    content_parts = []
    reasoning_parts = []
    chunk_count = 0
    usage = {}
    timings = {}

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except json.JSONDecodeError:
                continue
            if "usage" in evt and evt["usage"]:
                usage = evt["usage"]
            if "timings" in evt and evt["timings"]:
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_parts.append(c)
                    chunk_count += 1
                if r:
                    reasoning_parts.append(r)
                    chunk_count += 1

    t_end = time.perf_counter()
    ttft = (t_first - t_start) if t_first else (t_end - t_start)
    gen_time = (t_end - t_first) if t_first else 0.0
    total_time = t_end - t_start

    prompt_tokens = usage.get("prompt_tokens") or timings.get("prompt_n") or 0
    completion_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or chunk_count

    server_pp_tps = round(timings["prompt_per_second"], 2) if timings.get("prompt_per_second") else None
    server_tg_tps = round(timings["predicted_per_second"], 2) if timings.get("predicted_per_second") else None

    client_pp_tps = round((prompt_tokens / ttft), 2) if (prompt_tokens > 0 and ttft > 0) else 0.0
    client_tg_tps = round(((completion_tokens - 1) / gen_time), 2) if (completion_tokens > 1 and gen_time > 0) else 0.0
    e2e_tg_tps = round((completion_tokens / total_time), 2) if (completion_tokens > 0 and total_time > 0) else 0.0

    timing_source = "server" if server_tg_tps is not None else "client"

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft, 3),
        "gen_s": round(gen_time, 3),
        "total_s": round(total_time, 3),
        "timing_source": timing_source,
        "pp_tps": server_pp_tps if server_pp_tps is not None else client_pp_tps,
        "tg_tps": server_tg_tps if server_tg_tps is not None else client_tg_tps,
        "server_pp_tps": server_pp_tps,
        "server_tg_tps": server_tg_tps,
        "client_pp_tps": client_pp_tps,
        "client_tg_tps": client_tg_tps,
        "e2e_tg_tps": e2e_tg_tps,
        "draft_accepted": timings.get("draft_n_accepted"),
        "draft_total": timings.get("draft_n"),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "vram_used_mb": get_gpu_mem_mb()[0],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--tests", default="code_gen,algo_reasoning,prose_explain,json_structured,long_8k")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--warmup", action="store_true", help="Run a short warmup call first")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.warmup:
        print("[warmup] Running short warmup prompt...", flush=True)
        w = run_chat_stream(args.url, args.model, "Be concise.", "Write a Python function `add(a, b)` returning a+b.", 64, thinking=False)
        print(f"[warmup] done: {w['completion_tokens']} tok @ {w['tg_tps']} tok/s ({w['timing_source']}, VRAM {w['vram_used_mb']} MB)", flush=True)

    selected = [t.strip() for t in args.tests.split(",") if t.strip()]
    results = {}

    for name in selected:
        if name.startswith("long_") and name.endswith("k") and name[5:-1].isdigit():
            k_val = int(name[5:-1])
            p = build_long_context_prompt(k_val * 1024)
        elif name in PROMPTS:
            p = PROMPTS[name]
        else:
            print(f"Unknown test: {name}", file=sys.stderr)
            continue

        print(f"\n=== Running test: {name} (thinking={args.thinking}) ===", flush=True)
        res = run_chat_stream(args.url, args.model, p["system"], p["user"], p["max_tokens"],
                              temperature=0.0, thinking=args.thinking)
        results[name] = {k: v for k, v in res.items() if k not in ("content", "reasoning")}
        results[name]["content_preview"] = res["content"][:220]
        if name.startswith("long_") and name.endswith("k") and name[5:-1].isdigit():
            found = ("QWEN4-BLACKWELL-9472-ALPHA" in res["content"]) and ("2.75" in res["content"]) and ("19" in res["content"])
            results[name]["needle_pass"] = found
        if name == "json_structured":
            try:
                txt = res["content"].strip()
                if txt.startswith("```"):
                    txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                json.loads(txt)
                results[name]["json_valid"] = True
            except Exception as e:
                results[name]["json_valid"] = False
                results[name]["json_error"] = str(e)

        acc_str = ""
        if res["draft_total"]:
            pct = 100.0 * res["draft_accepted"] / max(1, res["draft_total"])
            acc_str = f" | draft_acc={res['draft_accepted']}/{res['draft_total']} ({pct:.1f}%)"
        print(
            f"  pp={res['prompt_tokens']} tok @ srv={res['server_pp_tps']} / cli={res['client_pp_tps']} tok/s (TTFT {res['ttft_s']}s) | "
            f"tg={res['completion_tokens']} tok @ srv={res['server_tg_tps']} / cli={res['client_tg_tps']} / e2e={res['e2e_tg_tps']} tok/s "
            f"[{res['timing_source']}]{acc_str} | total={res['total_s']}s | VRAM={res['vram_used_mb']} MB",
            flush=True,
        )
        if "needle_pass" in results[name]:
            print(f"  needle_pass={results[name]['needle_pass']}", flush=True)
        if "json_valid" in results[name]:
            print(f"  json_valid={results[name]['json_valid']}", flush=True)

    tg_vals = [v["tg_tps"] for v in results.values() if v["tg_tps"] > 0]
    cli_vals = [v["client_tg_tps"] for v in results.values() if v["client_tg_tps"] > 0]
    avg_tg = round(sum(tg_vals) / len(tg_vals), 2) if tg_vals else 0.0
    avg_cli_tg = round(sum(cli_vals) / len(cli_vals), 2) if cli_vals else 0.0
    print(f"\n>>> SUMMARY avg_tg={avg_tg} tok/s (client_avg={avg_cli_tg} tok/s) across {len(tg_vals)} tests <<<", flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"avg_tg_tps": avg_tg, "avg_client_tg_tps": avg_cli_tg, "results": results}, f, indent=2)
        print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
