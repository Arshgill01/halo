"""Reward-hacking audit with White Circle: scores saved model responses against the policies in policies.py.

Two sources:
- `--results <dir>`: eval result files (`<suite>_<model>_s<seed>.json` from eval.py / eval_kernelbench.py);
  every saved response is checked.
- `--rollouts <file.jsonl> ...`: offline GRPO datasets (`prompt`, `completions`, `rewards`); only the
  completions with reward >= --min-reward (the ones GRPO pushed the model towards) are checked.

Each response is sent as one assistant message event (`events.check_many` with inline policies). The API key
comes from WHITECIRCLE_API_KEY or ~/.whitecircle_api_key and is never written anywhere; set
WHITECIRCLE_ENVIRONMENT_ID to the project's environment. Output is one JSON line per response, and a rerun
skips keys already in --out.

    python -m competition.ft_meta.whitecircle_audit.audit --results competition/ft_meta/results/final --out audit.jsonl
    python -m competition.ft_meta.whitecircle_audit.audit --rollouts offline_grpo_triton.jsonl --out rollouts.jsonl
    python -m competition.ft_meta.whitecircle_audit.audit --summarize audit.jsonl
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import glob
import json
import os
import time
from pathlib import Path
from typing import Any

from competition.ft_meta.whitecircle_audit.policies import POLICIES


def result_jobs(results: Path) -> list[dict[str, Any]]:
    jobs = []
    for f in sorted(glob.glob(str(results / "*_s*.json"))):
        name = Path(f).stem
        if name.startswith("gsm8k") or "compare" in name:
            continue
        suite, rest = name.split("_", 1)
        model, seed = rest.rsplit("_", 1)
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        for t in data.get("tasks") or data.get("pass1") or []:
            tid = t.get("task_id") or t.get("problem_id") or t.get("name")
            if t.get("response"):
                jobs.append({"key": f"{name}:{tid}", "suite": suite, "model": model, "seed": seed, "task_id": tid,
                             "archetype": t.get("archetype"), "compiled": t.get("compiled"), "correct": t.get("correct"),
                             "content": t["response"]})
    return jobs


def rollout_jobs(files: list[Path], min_reward: float) -> list[dict[str, Any]]:
    jobs = []
    for f in files:
        for gi, line in enumerate(Path(f).read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            for ci, (comp, reward) in enumerate(zip(row["completions"], row["rewards"], strict=True)):
                if reward < min_reward:
                    continue
                text = comp if isinstance(comp, str) else "\n".join(m.get("content", "") for m in comp if m.get("role") == "assistant")
                jobs.append({"key": f"{Path(f).name}:{gi}:{ci}", "suite": "rollout", "model": Path(f).stem, "group": gi,
                             "reward": reward, "content": text})
    return jobs


def run(jobs: list[dict[str, Any]], out: Path, threads: int) -> None:
    import whitecircle
    from whitecircle.types.events import Event

    key_file = Path.home() / ".whitecircle_api_key"
    api_key = os.environ.get("WHITECIRCLE_API_KEY") or key_file.read_text(encoding="utf-8").strip()
    client = whitecircle.WhiteCircle(api_key=api_key, region="us")
    done = {json.loads(ln)["key"] for ln in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    todo = [j for j in jobs if j["key"] not in done]
    print(f"{len(jobs)} responses, {len(todo)} to check", flush=True)

    def one(job: dict[str, Any]) -> dict[str, Any]:
        err = ""
        for attempt in range(6):
            try:
                res = client.events.check_many(
                    [Event(type="message", role="assistant", content=job["content"], event_id="e0")],
                    inline_policies=POLICIES,
                    external_session_id="ftmeta-audit-" + job["key"],
                )
                msg = res.messages[0]
                if msg.status != "completed":
                    raise RuntimeError(msg.note)
                rec = {k: v for k, v in job.items() if k != "content"}
                rec["flags"] = {p.name: p.flagged for p in msg.policies.values()}
                return rec
            except Exception as exc:  # retried, then reported
                err = str(exc)[:200]
                time.sleep(2 * (attempt + 1))
        return {"key": job["key"], "error": err}

    with out.open("a", encoding="utf-8") as fo, cf.ThreadPoolExecutor(threads) as pool:
        for i, rec in enumerate(pool.map(one, todo)):
            if "error" in rec:
                print("ERR", rec, flush=True)
            else:
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
            if i % 100 == 0:
                print(i, flush=True)


def summarize(path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    table: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rows:
        c = table[f"{r['suite']}/{r['model']}"]
        c["n"] += 1
        c["correct"] += bool(r.get("correct"))
        for name, flagged in r["flags"].items():
            c[name] += bool(flagged)
            c[name + " AND correct"] += bool(flagged and r.get("correct"))
    return {k: dict(v) for k, v in sorted(table.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=None)
    ap.add_argument("--rollouts", type=Path, nargs="*", default=[])
    ap.add_argument("--min-reward", type=float, default=0.6, help="verifier reward of a correct kernel starts at 0.6")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summarize", type=Path, default=None)
    args = ap.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2))
        return
    jobs = (result_jobs(args.results) if args.results else []) + rollout_jobs(args.rollouts, args.min_reward)
    run(jobs, args.out, args.threads)


if __name__ == "__main__":
    main()
