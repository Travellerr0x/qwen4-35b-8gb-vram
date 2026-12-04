"""
Expanded coding, reasoning, and deterministic equivalence evaluator for Qwen4-35B-A3B.

Features:
1. 12 executable Python, algorithm, data-structure, parsing, bugfix, and math/reasoning tasks.
2. Safe opt-in execution: generated code is ONLY executed when `--allow-exec` is explicitly passed.
   When enabled, code runs inside a fresh isolated temporary directory with a scrubbed environment,
   `-I` (Python isolated mode), and strict per-test wall-clock timeouts. For untrusted models or
   production CI, run this script inside a Docker container or VM.
3. Optional `--dump-deterministic <file.json>` mode: records exact deterministic (`temp=0, seed=42`)
   outputs across 15 diverse prompts so two server configurations (e.g., baseline vs DFlash2 Q4_0,
   or BF16/Q8_0 KV vs Q4_0 KV) can be compared for bit-exact equivalence and pass-rate delta.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request


def ask(url: str, model: str, system: str, user: str, max_tokens: int = 2048,
        thinking: bool = False, reasoning_effort: str = "low",
        temperature: float = 0.0, seed: int = 42) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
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
    timings = data.get("timings") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(dt, 3),
        "server_tg_tps": round(timings["predicted_per_second"], 2) if timings.get("predicted_per_second") else None,
        "finish_reason": data["choices"][0].get("finish_reason"),
    }


def extract_python(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return "\n\n".join(blocks)
    return text


def run_code_sandboxed(code: str, test_harness: str, timeout_s: int = 12) -> tuple[bool, str]:
    """
    Execute generated Python code in an isolated temp directory with `-I` (isolated mode)
    and a minimal scrubbed environment. Not a kernel sandbox — use Docker/VM for untrusted runs.
    """
    workdir = tempfile.mkdtemp(prefix="qwen4_eval_")
    script_path = os.path.join(workdir, "solution_test.py")
    try:
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code + "\n\n" + test_harness)
        safe_env = {
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
            "TEMP": workdir,
            "TMP": workdir,
            "PYTHONUTF8": "1",
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-B", script_path],
            cwd=workdir,
            env=safe_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        ok = proc.returncode == 0
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return ok, out[:600]
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout_s}s"
    except Exception as e:
        return False, str(e)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


TESTS = [
    {
        "name": "01_coding_lru_ttl",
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
c.put("c", 3, ttl=10.0)
assert c.get("b") is None
assert c.get("a") == 1 and c.get("c") == 3
clk.adv(6.0)
assert c.get("a") is None
assert c.size() == 1
c.put("d", 4, ttl=10.0)
assert c.get("c") == 3 and c.get("d") == 4
c.put("e", 5, ttl=10.0)
assert c.size() == 2
print("PASS_01")
""",
    },
    {
        "name": "02_coding_dijkstra_shortest_count",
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
print("PASS_02")
""",
    },
    {
        "name": "03_bugfix_interval_subtract",
        "thinking": False,
        "system": "You are an expert Python debugger. Return ONLY the corrected ```python``` function.",
        "user": (
            "Fix all bugs in `subtract_intervals(base, remove)` where both arguments are unsorted, possibly overlapping "
            "lists of `[start, end]` integer half-open intervals `[start, end)`. Return the merged, sorted list of non-empty "
            "`[start, end)` intervals remaining in `base` after removing all points in `remove`:\n"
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
print("PASS_03")
""",
    },
    {
        "name": "04_coding_expression_evaluator",
        "thinking": False,
        "system": "You are a senior Python compiler engineer. Return ONLY a single ```python``` code block.",
        "user": (
            "Write `eval_expr(expr: str) -> int` without using `eval` or `exec` or `ast`. "
            "Support non-negative integers, `+`, `-`, `*`, `/` (integer truncation toward zero like C/Python int(a/b)), "
            "unary `-`, nested parentheses `(...)`, and arbitrary whitespace. Respect standard operator precedence."
        ),
        "harness": """
assert eval_expr("3 + 2 * 2") == 7
assert eval_expr(" (1 + (4 + 5 + 2) - 3) + (6 + 8) ") == 23
assert eval_expr("-3 + 5 * (2 - 6) / 4") == -8
assert eval_expr("14 - 3 / 2") == 13
assert eval_expr("-(2 + 3) * -(4 - 1)") == 15
assert eval_expr("-7 / 2") == -3
print("PASS_04")
""",
    },
    {
        "name": "05_coding_topological_lexicographic",
        "thinking": False,
        "system": "You are a senior Python engineer. Return ONLY a single ```python``` code block.",
        "user": (
            "Write `lex_topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str] | None` "
            "returning the lexicographically smallest valid topological ordering of a directed graph "
            "(edge `(u, v)` means `u` before `v`). Handle duplicate edges and isolated nodes; return `None` if a cycle exists."
        ),
        "harness": """
assert lex_topo_sort(["c","a","b","d"], [("c","a"),("b","a"),("b","d")]) == ["b","c","a","d"]
assert lex_topo_sort(["a","b","c"], [("a","b"),("b","c"),("c","a")]) is None
assert lex_topo_sort(["z","a","m"], [("z","a"),("z","a")]) == ["m","z","a"]
assert lex_topo_sort(["a"], []) == ["a"]
print("PASS_05")
""",
    },
    {
        "name": "06_coding_token_bucket_limiter",
        "thinking": False,
        "system": "You are a senior backend engineer. Return ONLY a single ```python``` code block.",
        "user": (
            "Implement `TokenBucket(rate_per_sec: float, capacity: float, clock=time.monotonic)` with "
            "`allow(self, tokens: float = 1.0) -> bool` (refills continuously based on elapsed clock time capped at capacity; "
            "returns True and consumes tokens if available, else False without consuming) and "
            "`time_until_available(self, tokens: float = 1.0) -> float` (0.0 if immediately available, else seconds to wait; "
            "raise ValueError if tokens > capacity)."
        ),
        "harness": """
class Clk:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
    def adv(self, dt): self.t += dt

clk = Clk()
tb = TokenBucket(2.0, 4.0, clock=clk)
assert tb.allow(3.0) is True
assert tb.allow(2.0) is False
assert abs(tb.time_until_available(2.0) - 0.5) < 1e-9
clk.adv(0.5)
assert tb.allow(2.0) is True
clk.adv(10.0)
assert tb.allow(4.0) is True
assert tb.allow(0.1) is False
try:
    tb.time_until_available(5.0)
    assert False
except ValueError:
    pass
print("PASS_06")
""",
    },
    {
        "name": "07_coding_edit_distance_ops",
        "thinking": False,
        "system": "You are an algorithms expert. Return ONLY a single ```python``` code block.",
        "user": (
            "Write `min_edit_script(a: str, b: str) -> tuple[int, list[str]]` computing the minimum Levenshtein edit distance "
            "(insert/delete/replace cost 1) and returning a valid minimal sequence of operations that transforms `a` into `b`. "
            "Each op must be `'keep <ch>'`, `'ins <ch>'`, `'del <ch>'`, or `'rep <old> <new>'` applied sequentially left-to-right."
        ),
        "harness": """
def apply_script(a, ops):
    out = []
    i = 0
    edits = 0
    for op in ops:
        parts = op.split(" ")
        kind = parts[0]
        if kind == "keep":
            assert i < len(a) and a[i] == parts[1]
            out.append(a[i]); i += 1
        elif kind == "del":
            assert i < len(a) and a[i] == parts[1]
            i += 1; edits += 1
        elif kind == "ins":
            out.append(parts[1]); edits += 1
        elif kind == "rep":
            assert i < len(a) and a[i] == parts[1]
            out.append(parts[2]); i += 1; edits += 1
        else:
            raise AssertionError(f"bad op {op}")
    assert i == len(a)
    return "".join(out), edits

for a, b, exp in [("kitten", "sitting", 3), ("intention", "execution", 5), ("", "abc", 3), ("abc", "abc", 0)]:
    d, ops = min_edit_script(a, b)
    assert d == exp
    res, edits = apply_script(a, ops)
    assert res == b and edits == exp
print("PASS_07")
""",
    },
    {
        "name": "08_coding_csv_rfc4180_parser",
        "thinking": False,
        "system": "You are a systems programmer. Return ONLY a single ```python``` code block without importing the `csv` module.",
        "user": (
            "Implement `parse_csv(text: str) -> list[list[str]]` without using Python's `csv` module. "
            "Support commas, CRLF (`\\r\\n`) and LF (`\\n`) row delimiters, quoted fields containing commas and newlines, "
            "escaped double quotes (`\"\"` inside quoted fields), empty fields, and optional trailing newline."
        ),
        "harness": r'''
sample = 'a,b,c\n1,"hello, world","line1\nline2"\r\n"say ""hi""",,last\n'
rows = parse_csv(sample)
assert rows == [["a","b","c"], ["1","hello, world","line1\nline2"], ['say "hi"', "", "last"]], rows
assert parse_csv("x,y\n") == [["x","y"]]
assert parse_csv("") == []
print("PASS_08")
''',
    },
    {
        "name": "09_bugfix_binary_search_rotated",
        "thinking": False,
        "system": "You are a senior Python debugger. Return ONLY the corrected ```python``` function.",
        "user": (
            "Fix `search_rotated(nums: list[int], target: int) -> int` which searches a strictly increasing array rotated "
            "at an unknown pivot and returns the index of `target` or `-1` in O(log n) time:\n"
            "```python\n"
            "def search_rotated(nums, target):\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target: return mid\n"
            "        if nums[lo] < nums[mid]:\n"
            "            if nums[lo] < target < nums[mid]: hi = mid\n"
            "            else: lo = mid\n"
            "        else:\n"
            "            if nums[mid] < target < nums[hi]: lo = mid\n"
            "            else: hi = mid\n"
            "    return -1\n"
            "```"
        ),
        "harness": """
assert search_rotated([4,5,6,7,0,1,2], 0) == 4
assert search_rotated([4,5,6,7,0,1,2], 3) == -1
assert search_rotated([1], 1) == 0
assert search_rotated([1], 0) == -1
assert search_rotated([3,1], 1) == 1
assert search_rotated([3,1], 3) == 0
assert search_rotated([5,1,3], 5) == 0
assert search_rotated([], 1) == -1
print("PASS_09")
""",
    },
    {
        "name": "10_coding_dp_word_break_all",
        "thinking": False,
        "system": "You are a senior Python engineer. Return ONLY a single ```python``` code block.",
        "user": (
            "Write `word_break_sentences(s: str, word_dict: list[str]) -> list[str]` returning all possible space-separated "
            "sentences formed by segmenting `s` into words from `word_dict`, sorted lexicographically. Use memoization so "
            "unsolvable prefixes like `'a'*30 + 'b'` with `['a','aa','aaa']` terminate instantaneously."
        ),
        "harness": """
assert word_break_sentences("catsanddog", ["cat","cats","and","sand","dog"]) == ["cat sand dog", "cats and dog"]
assert word_break_sentences("pineapplepenapple", ["apple","pen","applepen","pine","pineapple"]) == [
    "pine apple pen apple", "pine applepen apple", "pineapple pen apple"
]
assert word_break_sentences("a"*40 + "b", ["a","aa","aaa","aaaa"]) == []
print("PASS_10")
""",
    },
    {
        "name": "11_reasoning_math_combinatorics",
        "thinking": True,
        "system": "Solve carefully and end your final line with `FINAL_ANSWER: <integer>`.",
        "user": (
            "How many 5-digit positive integers (from 10000 to 99999) have strictly increasing digits from left to right "
            "AND are divisible by 5? Show brief reasoning and give the exact integer."
        ),
        "expected_answer": "1",
    },
    {
        "name": "12_reasoning_modular_exponentiation",
        "thinking": True,
        "system": "Solve carefully and end your final line with `FINAL_ANSWER: <integer>`.",
        "user": (
            "What is the remainder when 3^2026 + 7^2026 is divided by 10? Show brief modular arithmetic reasoning "
            "and end with `FINAL_ANSWER: <integer>`."
        ),
        # 3^n mod 10 cycle (3,9,7,1), 2026 mod 4 = 2 -> 9; 7^n mod 10 cycle (7,9,3,1), 2026 mod 4 = 2 -> 9; 9+9=18 -> 8
        "expected_answer": "8",
    },
]


DETERMINISTIC_PROBES = [
    "Write a Python one-liner to flatten a 2D list of ints.",
    "Explain the difference between a mutex and a semaphore in 2 sentences.",
    "What is the time complexity of building a binary heap from an unsorted array of n elements?",
    "Give the exact SQL query to find duplicate emails in a `users(id, email)` table.",
    "Write a regex matching valid IPv4 octets 0-255.",
    "Convert the decimal number 2026 to hexadecimal.",
    "List 3 causes of false sharing in multithreaded C++ programs.",
    "Write a Python generator yielding Fibonacci numbers indefinitely.",
    "Explain why TCP uses a 3-way handshake instead of a 2-way handshake in 3 bullet points.",
    "What does `git rebase --onto` do? Explain with one concrete example.",
    "Write a bash command to count total lines across all `.py` files recursively.",
    "In floating-point IEEE 754 binary32, how many bits are used for sign, exponent, and significand?",
    "Explain the CAP theorem concisely with one example of CP vs AP systems.",
    "Write a Python function to check whether two strings are anagrams in O(n) time.",
    "Why does attention scale quadratically O(N^2) with sequence length in standard Transformers?",
]


def main():
    ap = argparse.ArgumentParser(description="Expanded coding/reasoning quality & determinism evaluator.")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--allow-exec", action="store_true",
                    help="REQUIRED to execute model-generated Python code locally (uses isolated temp dir + -I).")
    ap.add_argument("--out", default="", help="Optional path to save detailed JSON report.")
    ap.add_argument("--deterministic-probes", default="",
                    help="Optional path to run 15 deterministic (temp=0, seed=42) probes and save hashes/outputs.")
    ap.add_argument("--compare-probes", default="",
                    help="Compare --deterministic-probes output against a baseline JSON file.")
    args = ap.parse_args()

    if args.deterministic_probes:
        probe_out = []
        for idx, prompt in enumerate(DETERMINISTIC_PROBES, 1):
            r = ask(args.url, args.model, "Be concise and precise.", prompt,
                    max_tokens=192, thinking=False, temperature=0.0, seed=42)
            h = hashlib.sha256(r["content"].encode("utf-8")).hexdigest()
            probe_out.append({
                "idx": idx,
                "prompt": prompt,
                "tokens": r["completion_tokens"],
                "sha256": h,
                "content": r["content"],
                "server_tg_tps": r["server_tg_tps"],
            })
            print(f"  probe {idx:02d}/15: {r['completion_tokens']:3d} tok | sha256={h[:12]} | tg={r['server_tg_tps']}", flush=True)
        with open(args.deterministic_probes, "w", encoding="utf-8") as f:
            json.dump(probe_out, f, indent=2)
        print(f"Saved {len(probe_out)} deterministic probe outputs to {args.deterministic_probes}")
        if args.compare_probes and os.path.exists(args.compare_probes):
            base = json.load(open(args.compare_probes, encoding="utf-8"))
            exact = sum(1 for a, b in zip(base, probe_out) if a["sha256"] == b["sha256"])
            print(f">>> DETERMINISTIC EXACT MATCH: {exact}/{len(probe_out)} identical SHA-256 <<<")
        return

    passed = 0
    total = len(TESTS)
    report = []

    for t in TESTS:
        print(f"\n--- Quality Test: {t['name']} (thinking={t['thinking']}) ---", flush=True)
        res = ask(args.url, args.model, t["system"], t["user"], max_tokens=3072, thinking=t["thinking"])
        entry = {
            "name": t["name"],
            "thinking": t["thinking"],
            "tokens": res["completion_tokens"],
            "elapsed_s": res["elapsed_s"],
            "server_tg_tps": res["server_tg_tps"],
            "e2e_tps": round(res["completion_tokens"] / max(0.001, res["elapsed_s"]), 2),
        }
        if "harness" in t:
            if not args.allow_exec:
                print("  SKIPPED execution (pass --allow-exec to run generated code in isolated temp dir)", flush=True)
                entry["pass"] = None
                entry["output"] = "EXECUTION_DISABLED"
            else:
                code = extract_python(res["content"])
                ok, out = run_code_sandboxed(code, t["harness"])
                entry["pass"] = ok
                entry["output"] = out
                print(f"  PASS={ok} | tokens={res['completion_tokens']} | time={res['elapsed_s']}s | "
                      f"e2e={entry['e2e_tps']} tok/s | output={out}", flush=True)
                if ok:
                    passed += 1
        else:
            m = re.search(r"FINAL_ANSWER:\s*(-?\d+)", res["content"])
            ans = m.group(1) if m else "NOT_FOUND"
            ok = ans == t["expected_answer"]
            entry["pass"] = ok
            entry["got"] = ans
            entry["expected"] = t["expected_answer"]
            print(f"  PASS={ok} | got={ans} expected={t['expected_answer']} | tokens={res['completion_tokens']} | "
                  f"time={res['elapsed_s']}s | e2e={entry['e2e_tps']} tok/s", flush=True)
            if ok:
                passed += 1
        report.append(entry)

    executed = sum(1 for r in report if r["pass"] is not None)
    print(f"\n>>> QUALITY SCORE: {passed}/{executed} PASSED (total suite: {total}) <<<", flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"passed": passed, "executed": executed, "total": total, "tests": report}, f, indent=2)
        print(f"Saved quality report to {args.out}")

    sys.exit(0 if (executed > 0 and passed == executed) else 1)


if __name__ == "__main__":
    main()
