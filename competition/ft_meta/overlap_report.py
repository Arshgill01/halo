"""Train/eval overlap report: exact, template and nearest-neighbour matches of each eval item against training.

For every eval item (the frozen test suite, the dev split, optionally KernelBench L1) it reports:
- exact: the task fingerprint or the full prompt also appears in training;
- template: the reference code matches a training item once numeric literals and comments are removed;
- nn_jaccard: the highest Jaccard similarity of token 4-grams between its reference code and any training item.

Training items come from the task files every training stage drew from. Runs on CPU:

    python -m competition.ft_meta.overlap_report --train <train_tasks.jsonl> [...] --out overlap.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any

from competition.ft_meta.eval import build_tasks

NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")
COMMENT_RE = re.compile(r"#[^\n]*")
TOKEN_RE = re.compile(r"\w+|[^\s\w]")


def reference_body(code: str) -> str:
    """The `ref_fn` definition, or the `class Model` definition of a module-format task."""
    m = re.search(r"^(def ref_fn|class Model\b).*?(?=^\S|\Z)", code, re.S | re.M)
    return m.group(0) if m else code


def template(code: str) -> str:
    return " ".join(NUM_RE.sub("N", COMMENT_RE.sub("", code)).split())


def shingles(code: str, n: int = 4) -> frozenset[tuple[str, ...]]:
    toks = TOKEN_RE.findall(template(code))
    return frozenset(tuple(toks[i : i + n]) for i in range(max(1, len(toks) - n + 1)))


def jaccard(a: frozenset[Any], b: frozenset[Any]) -> float:
    return len(a & b) / max(1, len(a | b))


def load_train(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                body = reference_body(r["ref_code"])
                rows.append({"fp": r["fingerprint"], "prompt": r["prompt"], "archetype": r["archetype"], "tpl": template(body), "sh": shingles(body)})
    return rows


def report(items: list[dict[str, Any]], train: list[dict[str, Any]]) -> dict[str, Any]:
    fps = {r["fp"] for r in train}
    prompts = {r["prompt"] for r in train}
    tpls = {r["tpl"] for r in train}
    by_group: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        sh = shingles(it["body"])
        best = max(train, key=lambda r: jaccard(sh, r["sh"]))
        rec = {
            "id": it["id"],
            "group": it["group"],
            "archetype": it["archetype"],
            "exact": it.get("fp") in fps or it.get("prompt") in prompts,
            "template": template(it["body"]) in tpls,
            "nn_jaccard": round(jaccard(sh, best["sh"]), 3),
            "nn_train_archetype": best["archetype"],
        }
        by_group.setdefault(it["group"], []).append(rec)
    summary = {
        g: {
            "n": len(rs),
            "exact": sum(r["exact"] for r in rs),
            "template": sum(r["template"] for r in rs),
            "nn_jaccard_median": round(statistics.median(r["nn_jaccard"] for r in rs), 3),
            "nn_jaccard_max": max(r["nn_jaccard"] for r in rs),
            "nn_jaccard_ge_0.8": sum(r["nn_jaccard"] >= 0.8 for r in rs),
        }
        for g, rs in by_group.items()
    }
    return {"summary": summary, "items": [r for rs in by_group.values() for r in rs]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, nargs="+", required=True, help="Training task .jsonl files")
    ap.add_argument("--kernelbench", type=Path, default=None, help="Optional .jsonl of KernelBench rows (problem_id, name, code)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    train = load_train(args.train)
    items = []
    for suite in ("test", "dev"):
        tasks, _ = build_tasks(suite, None)
        items += [
            {"id": t.task_id, "group": t.split, "archetype": t.archetype, "fp": t.fingerprint, "prompt": t.prompt, "body": reference_body(t.ref_code)}
            for t in tasks
        ]
    if args.kernelbench:
        for line in args.kernelbench.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            items.append({"id": f"kb_l1_{r['problem_id']}", "group": "kernelbench_l1", "archetype": r["name"], "body": reference_body(r["code"])})
    out = report(items, train)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
