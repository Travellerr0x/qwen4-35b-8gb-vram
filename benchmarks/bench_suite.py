"""
Standardized throughput & quality benchmark suite for Qwen4-35B-A3B local inference.
Works against any OpenAI-compatible server (llama-server, ninfer-serve, etc.).
Measures sustained single-stream decode TPS, prefill TPS, TTFT, VRAM/RAM usage,
and validates coding/reasoning quality.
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
}


def build_long_context_prompt(target_tokens_approx: int = 8192) -> dict:
    """Build a ~8K-token synthetic codebase + hidden bug/fact needle for prefill + retrieval testing."""
    filler_block = (
        "def process_record_{i}(payload: dict[str, int], scale: float = 1.0) -> float:\n"
        "    total = 0.0\n"
        "    for k, v in payload.items():\n"
        "        if v > 0:\n"
        "            total += (v * scale) / (len(k) + 1)\n"
        "    return round(total, 4)\n\n"
    )
    chunks = []
    # ~45 tokens per block -> ~180 blocks for ~8100 tokens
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

    with urllib.request.urlopen(req, timeout=300) as resp:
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

    # Prefer server-reported timings if present, else compute client-side
    server_pp_tps = timings.get("prompt_per_second")
    server_tg_tps = timings.get("predicted_per_second")

    client_pp_tps = (prompt_tokens / ttft) if (prompt_tokens > 0 and ttft > 0) else 0.0
    client_tg_tps = ((completion_tokens - 1) / gen_time) if (completion_tokens > 1 and gen_time > 0) else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft, 3),
        "gen_s": round(gen_time, 3),
        "total_s": round(total_time, 3),
        "pp_tps": round(server_pp_tps if server_pp_tps else client_pp_tps, 2),
        "tg_tps": round(server_tg_tps if server_tg_tps else client_tg_tps, 2),
        "client_tg_tps": round(client_tg_tps, 2),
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
        print(f"[warmup] done: {w['completion_tokens']} tok @ {w['tg_tps']} tok/s (VRAM {w['vram_used_mb']} MB)", flush=True)

    selected = [t.strip() for t in args.tests.split(",") if t.strip()]
    results = {}

    for name in selected:
        if name == "long_8k":
            p = build_long_context_prompt(8192)
        elif name == "long_16k":
            p = build_long_context_prompt(16384)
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
        if name == "long_8k" or name == "long_16k":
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
            f"  pp={res['prompt_tokens']} tok @ {res['pp_tps']} tok/s (TTFT {res['ttft_s']}s) | "
            f"tg={res['completion_tokens']} tok @ {res['tg_tps']} tok/s (client {res['client_tg_tps']}){acc_str} | "
            f"VRAM={res['vram_used_mb']} MB",
            flush=True,
        )
        if "needle_pass" in results[name]:
            print(f"  needle_pass={results[name]['needle_pass']}", flush=True)
        if "json_valid" in results[name]:
            print(f"  json_valid={results[name]['json_valid']}", flush=True)

    tg_vals = [v["tg_tps"] for k, v in results.items() if v["tg_tps"] > 0]
    avg_tg = round(sum(tg_vals) / len(tg_vals), 2) if tg_vals else 0.0
    print(f"\n>>> SUMMARY avg_tg={avg_tg} tok/s across {len(tg_vals)} tests <<<", flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"avg_tg_tps": avg_tg, "results": results}, f, indent=2)
        print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
