"""
Executable coding, reasoning, and instruction-following quality evaluator for Qwen4-35B-A3B.
Sends coding & logic tasks to an OpenAI-compatible server, extracts generated Python code,
and executes real unit tests in a subprocess to verify functional correctness.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request


def ask(url: str, model: str, system: str, user: str, max_tokens: int = 1024,
        thinking: bool = True, reasoning_effort: str = "low", temperature: float = 0.0) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if not thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "off"
    else:
        payload["reasoning_effort"] = reasoning_effort

    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = data.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(dt, 2),
        "finish_reason": data["choices"][0].get("finish_reason"),
    }


def extract_python(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return "\n\n".join(blocks)
    return text


def run_code_with_tests(code: str, test_harness: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code + "\n\n" + test_harness)
        path = f.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=15)
        ok = proc.returncode == 0
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return ok, out[:600]
    except Exception as e:
        return False, str(e)


TESTS = [
    {
        "name": "coding_lru_ttl",
        "thinking": False,
        "system": "You are a senior Python engineer. Return ONLY a single ```python``` code block with no explanation.",
        "user": (
            "Implement class `TTLLRUCache` with `__init__(self, capacity: int, clock=time.monotonic)`, "
            "`get(self, key)` returning value or None (expired entries count as miss and are removed), "
            "`put(self, key, value, ttl: float | None = None)` (updating existing key refreshes LRU and TTL; "
            "if capacity exceeded, purge expired entries first, then evict least-recently-used non-expired entry), "
            "and `size(self) -> int` returning count of non-expired entries. Must be O(1) for get/put without OrderedDict."
        ),
        "harness": """
class FakeClock:
    def __init__(self): self.t = 100.0
    def __call__(self): return self.t
    def adv(self, dt): self.t += dt

clk = FakeClock()
c = TTLLRUCache(2, clock=clk)
c.put("a", 1, ttl=5.0)
c.put("b", 2, ttl=10.0)
assert c.get("a") == 1
c.put("c", 3, ttl=10.0)  # 'b' is LRU, should be evicted
assert c.get("b") is None
assert c.get("a") == 1
assert c.get("c") == 3
clk.adv(6.0)  # 'a' expired, 'c' still valid
assert c.get("a") is None
assert c.size() == 1
c.put("d", 4, ttl=10.0)
assert c.get("c") == 3 and c.get("d") == 4
c.put("e", 5, ttl=10.0)  # 'c' was accessed before 'd', wait both accessed -> 'c' is LRU
assert c.size() == 2
print("ALL_LRU_TTL_TESTS_PASSED")
""",
    },
    {
        "name": "coding_dijkstra_shortest_count",
        "thinking": True,
        "system": "You are an algorithms expert. Include a clean ```python``` code block implementing the requested function.",
        "user": (
            "Write a Python function `count_shortest_paths(n: int, edges: list[tuple[int, int, int]]) -> tuple[int, int]` "
            "for a directed graph with nodes `1..n` and non-negative weighted edges `(u, v, w)`. "
            "Return `(min_dist, count_mod)` where `min_dist` is the shortest path distance from 1 to n (or -1 if unreachable), "
            "and `count_mod` is the number of distinct shortest paths modulo 10**9 + 7 (0 if unreachable). "
            "Handle parallel edges and zero-weight edges properly (assume no zero-weight cycles)."
        ),
        "harness": """
assert count_shortest_paths(4, [(1,2,1),(1,3,1),(2,4,1),(3,4,1)]) == (2, 2)
assert count_shortest_paths(4, [(1,2,1),(1,2,1),(2,4,2)]) == (3, 2)
assert count_shortest_paths(3, [(1,2,5)]) == (-1, 0)
assert count_shortest_paths(4, [(1,2,0),(2,3,0),(1,3,0),(3,4,5)]) == (5, 2)
assert count_shortest_paths(5, [(1,2,2),(1,3,4),(2,3,2),(2,4,7),(3,5,3),(4,5,1),(2,5,5)]) == (7, 3)
print("ALL_DIJKSTRA_TESTS_PASSED")
""",
    },
    {
        "name": "coding_bugfix_interval_merge",
        "thinking": False,
        "system": "You are an expert Python debugger. Return ONLY the corrected ```python``` function.",
        "user": (
            "Fix all bugs in this interval subtraction function `subtract_intervals(base, remove)` where both arguments "
            "are unsorted, possibly overlapping lists of `[start, end]` integer half-open intervals `[start, end)`. "
            "Return the merged, sorted list of non-empty `[start, end)` intervals remaining in `base` after removing all points in `remove`:\n"
            "```python\n"
            "def subtract_intervals(base, remove):\n"
            "    res = []\n"
            "    for a, b in base:\n"
            "        for c, d in remove:\n"
            "            if c <= a and d >= b: continue\n"
            "            res.append([a, b])\n"
            "    return res\n"
            "```"
        ),
        "harness": """
assert subtract_intervals([[0, 10]], [[2, 5], [7, 8]]) == [[0, 2], [5, 7], [8, 10]]
assert subtract_intervals([[5, 10], [0, 6]], [[3, 8]]) == [[0, 3], [8, 10]]
assert subtract_intervals([[0, 5]], [[0, 5]]) == []
assert subtract_intervals([[0, 5]], [[5, 10], [-5, 0]]) == [[0, 5]]
assert subtract_intervals([[1, 10]], [[2, 4], [3, 6], [8, 12]]) == [[1, 2], [6, 8]]
assert subtract_intervals([], [[1, 2]]) == []
print("ALL_INTERVAL_TESTS_PASSED")
""",
    },
    {
        "name": "reasoning_math_combinatorics",
        "thinking": True,
        "system": "Solve carefully and end your final line with `FINAL_ANSWER: <integer>`.",
        "user": (
            "How many 5-digit positive integers (from 10000 to 99999) have strictly increasing digits from left to right "
            "AND are divisible by 5? Show brief reasoning and give the exact integer."
        ),
        "expected_answer": "1",  # Ending in 0 is impossible; ending in 5 requires 4 digits from {1,2,3,4} -> 12345 only
    },
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    args = ap.parse_args()

    passed = 0
    total = len(TESTS)
    for t in TESTS:
        print(f"\n--- Quality Test: {t['name']} (thinking={t['thinking']}) ---", flush=True)
        res = ask(args.url, args.model, t["system"], t["user"], max_tokens=3072, thinking=t["thinking"])
        if "harness" in t:
            code = extract_python(res["content"])
            ok, out = run_code_with_tests(code, t["harness"])
            print(f"  PASS={ok} | tokens={res['completion_tokens']} | time={res['elapsed_s']}s | output={out}", flush=True)
            if ok:
                passed += 1
        else:
            m = re.search(r"FINAL_ANSWER:\s*(-?\d+)", res["content"])
            ans = m.group(1) if m else "NOT_FOUND"
            ok = ans == t["expected_answer"]
            print(f"  PASS={ok} | got={ans} expected={t['expected_answer']} | tokens={res['completion_tokens']} | time={res['elapsed_s']}s", flush=True)
            if ok:
                passed += 1

    print(f"\n>>> QUALITY SCORE: {passed}/{total} PASSED <<<", flush=True)
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
