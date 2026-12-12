"""Summaries for the ft-meta evals: seed means, paired bootstrap intervals, and the frozen model-selection rule.

    # base vs trained on GlimmerKernelBench, KernelBench L1 or GSM8K (one result file per seed)
    python -m competition.ft_meta.summarize compare --kind gkb --a base_s*.json --b final_s*.json
    python -m competition.ft_meta.summarize compare --kind kb --a kb_base_s*.json --b kb_final_s*.json
    python -m competition.ft_meta.summarize compare --kind gsm8k --a gsm_base.json --b gsm_final.json

    # apply data/candidates.json's rule to dev-split results
    python -m competition.ft_meta.summarize select --dev-dir <dir> --base-gsm8k <file>

The interval for a difference resamples tasks (each task's score averaged over seeds), 10,000 draws, seed 0.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

CANDIDATES = Path(__file__).parent / "data" / "candidates.json"


def _load(paths: list[Path]) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def _rows(run: dict[str, Any], kind: str) -> dict[str, dict[str, Any]]:
    if kind == "kb":
        return {f"kb_{r['problem_id']}": {**r, "split": "kernelbench_l1"} for r in run["pass1"]}
    return {r["task_id"]: r for r in run["tasks"]}


def _ci(diffs: list[float], draws: int = 10_000) -> tuple[float, float]:
    rng = random.Random(0)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def _seed_stats(vals: list[float]) -> dict[str, Any]:
    return {
        "mean": round(100 * statistics.mean(vals), 2),
        "std": round(100 * statistics.stdev(vals), 2) if len(vals) > 1 else None,
        "per_seed": [round(100 * v, 2) for v in vals],
    }


def compare_tasks(a_runs: list[dict[str, Any]], b_runs: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    gpus = {r["summary"].get("gpu") for r in a_runs + b_runs}
    if len(gpus) != 1:
        raise ValueError(f"Runs come from more than one GPU type ({gpus}); compare only same-GPU runs")
    a_rows = [_rows(r, kind) for r in a_runs]
    b_rows = [_rows(r, kind) for r in b_runs]
    ids = sorted(a_rows[0])
    if any(sorted(x) != ids for x in a_rows + b_rows):
        raise ValueError("Runs do not hold the same task ids")
    splits = sorted({a_rows[0][i]["split"] for i in ids})
    out: dict[str, Any] = {"gpu": a_runs[0]["summary"].get("gpu"), "seeds_a": [r["summary"]["seed"] for r in a_runs], "seeds_b": [r["summary"]["seed"] for r in b_runs]}
    for split in [*splits, "all"]:
        sid = [i for i in ids if split == "all" or a_rows[0][i]["split"] == split]
        res: dict[str, Any] = {"n": len(sid)}
        for metric in ("correct", "compiled"):
            a_seed = [statistics.mean(float(x[i][metric]) for i in sid) for x in a_rows]
            b_seed = [statistics.mean(float(x[i][metric]) for i in sid) for x in b_rows]
            a_task = [statistics.mean(float(x[i][metric]) for x in a_rows) for i in sid]
            b_task = [statistics.mean(float(x[i][metric]) for x in b_rows) for i in sid]
            lo, hi = _ci([b - a for a, b in zip(a_task, b_task, strict=True)])
            res[metric] = {
                "a": _seed_stats(a_seed),
                "b": _seed_stats(b_seed),
                "diff_pp": round(100 * (statistics.mean(b_seed) - statistics.mean(a_seed)), 2),
                "diff_ci95_pp": [round(100 * lo, 2), round(100 * hi, 2)],
            }
        # Speedup only where both models are correct on the same task and seed, so the task sets match.
        both = [
            (x[i]["speedup"], y[i]["speedup"])
            for x, y in zip(a_rows, b_rows, strict=False)
            for i in sid
            if x[i]["correct"] and y[i]["correct"] and x[i]["speedup"] > 0 and y[i]["speedup"] > 0
        ]
        res["speedup_on_both_correct"] = {
            "pairs": len(both),
            "geo_a": round(math.exp(statistics.mean(math.log(p[0]) for p in both)), 3) if both else None,
            "geo_b": round(math.exp(statistics.mean(math.log(p[1]) for p in both)), 3) if both else None,
        }
        out[split] = res
    return out


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def compare_gsm8k(a: dict[str, Any], b: dict[str, Any], skip_first: int = 0) -> dict[str, Any]:
    ha, hb = a.get("gsm8k_hits", a.get("hits")), b.get("gsm8k_hits", b.get("hits"))
    if len(ha) != len(hb) or a.get("keys") != b.get("keys"):
        raise ValueError("Runs hold different items")
    ha, hb = ha[skip_first:], hb[skip_first:]
    out: dict[str, Any] = {
        "n": len(ha),
        "items": f"{skip_first + 1}-{skip_first + len(ha)}",
        "split": a["summary"].get("gsm8k_split"),
        "gpu": [a["summary"].get("gpu"), b["summary"].get("gpu")],
    }
    for name, h in (("a", ha), ("b", hb)):
        lo, hi = _wilson(sum(h), len(h))
        out[name] = {"acc": round(100 * sum(h) / len(h), 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)]}
    lo, hi = _ci([y - x for x, y in zip(ha, hb, strict=True)])
    out["diff_pp"] = round(100 * (sum(hb) - sum(ha)) / len(ha), 2)
    out["diff_ci95_pp"] = [round(100 * lo, 2), round(100 * hi, 2)]
    return out


def select(dev_dir: Path, base_gsm8k: Path) -> dict[str, Any]:
    spec = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    base_acc = json.loads(base_gsm8k.read_text(encoding="utf-8"))["summary"]["gsm8k_acc"]
    table = []
    for order, c in enumerate(spec["candidates"]):
        s = json.loads((dev_dir / f"dev_{c['name']}.json").read_text(encoding="utf-8"))["summary"]
        if s["suite"] != "dev":
            raise ValueError(f"{c['name']}: not a dev-split result")
        n = s["overall"]["n"]
        table.append(
            {
                "name": c["name"],
                "order": order,
                "dev_correct": round(s["overall"]["correct_at_1"] * n),
                "dev_n": n,
                "by_split_correct": {k: round(v["correct_at_1"] * v["n"]) for k, v in s["by_split"].items()},
                "gsm8k_train_acc": s["gsm8k_acc"],
                "eligible": s["gsm8k_acc"] >= base_acc - 0.05,
                "gpu": s["gpu"],
            }
        )
    eligible = [r for r in table if r["eligible"]]
    if not eligible:
        return {"base_gsm8k_train_acc": base_acc, "table": table, "choice": None}
    top = max(r["dev_correct"] for r in eligible)
    tied = [r for r in eligible if r["dev_correct"] >= top - 2]
    choice = sorted(tied, key=lambda r: (-r["gsm8k_train_acc"], r["order"]))[0]
    return {"base_gsm8k_train_acc": base_acc, "table": table, "tied": [r["name"] for r in tied], "choice": choice["name"]}


def select_v3(ood2_dir: Path, dev_dir: Path) -> dict[str, Any]:
    """Preregistration v3: an adapter clears if its eval_ood2 gain over base has a 95% CI above 0."""
    spec = json.loads((CANDIDATES.parent / "candidates_v3.json").read_text(encoding="utf-8"))
    seeds = (42, 100, 2026)
    base = _load([ood2_dir / f"ood2_base_s{s}.json" for s in seeds])
    base_gsm = json.loads((dev_dir / "base_gsm8k_train.json").read_text(encoding="utf-8"))["summary"]["gsm8k_acc"]
    table = []
    for order, c in enumerate(spec["candidates"]):
        cmp = compare_tasks(base, _load([ood2_dir / f"ood2_{c['name']}_s{s}.json" for s in seeds]), "gkb")["eval_ood2"]["correct"]
        gsm = json.loads((dev_dir / f"dev_{c['name']}.json").read_text(encoding="utf-8"))["summary"]["gsm8k_acc"]
        table.append(
            {
                "name": c["name"],
                "order": order,
                "mean": cmp["b"]["mean"],
                "per_seed": cmp["b"]["per_seed"],
                "base_mean": cmp["a"]["mean"],
                "diff_pp": cmp["diff_pp"],
                "diff_ci95_pp": cmp["diff_ci95_pp"],
                "gsm8k_train_acc": gsm,
                "clears": cmp["diff_ci95_pp"][0] > 0 and gsm >= base_gsm - 0.05,
            }
        )
    clearing = [r for r in table if r["clears"]]
    if not clearing:
        return {"base_gsm8k_train_acc": base_gsm, "table": table, "choice": None, "outcome": "no adapter ships an improvement"}
    top = max(r["mean"] for r in clearing)
    tied = [r for r in clearing if r["mean"] >= top - 2.08]
    choice = sorted(tied, key=lambda r: (-r["gsm8k_train_acc"], r["order"]))[0]
    return {"base_gsm8k_train_acc": base_gsm, "table": table, "tied": [r["name"] for r in tied], "choice": choice["name"]}


def ship_explore(run_dir: Path, base_gsm8k: Path) -> dict[str, Any]:
    """Amendment 3: ship sft_v3 only if its eval_ood3 mean >= base, GSM8K >= base - 2 pp and IFEval CI low > -10 pp."""
    seeds = (42, 100, 2026)
    base_runs = _load([run_dir / f"ood3_base_s{s}.json" for s in seeds])
    out: dict[str, Any] = {"eval_ood3": {}}
    for name in ("sft_v3", "soup_c_v2"):
        files = [run_dir / f"ood3_{name}_s{s}.json" for s in seeds]
        if all(f.exists() for f in files):
            out["eval_ood3"][name] = compare_tasks(base_runs, _load(files), "gkb")["eval_ood3"]
    base_g = json.loads(base_gsm8k.read_text(encoding="utf-8"))
    out["gsm8k_sft_v3"] = compare_gsm8k(base_g, *_load([run_dir / "gsm8k_sft_v3.json"]))
    out["gsm8k_sft_v3_items_51_on"] = compare_gsm8k(base_g, *_load([run_dir / "gsm8k_sft_v3.json"]), skip_first=50)
    ife_base = json.loads((run_dir / "ifeval_base.json").read_text(encoding="utf-8"))
    out["ifeval"] = {n: compare_gsm8k(ife_base, *_load([run_dir / f"ifeval_{n}.json"])) for n in ("sft_v3", "soup_c_v2")
                     if (run_dir / f"ifeval_{n}.json").exists()}
    sft = out["eval_ood3"]["sft_v3"]["correct"]
    checks = {
        "eval_ood3_mean_at_least_base": sft["b"]["mean"] >= sft["a"]["mean"],
        "gsm8k_at_least_base_minus_2pp": out["gsm8k_sft_v3"]["diff_pp"] >= -2.0,
        "ifeval_ci_low_above_minus_10pp": out["ifeval"]["sft_v3"]["diff_ci95_pp"][0] > -10.0,
    }
    out["checks"] = checks
    out["ship"] = "sft_v3" if all(checks.values()) else "soup_c_v2"
    soup_ife = out["ifeval"].get("soup_c_v2")
    out["soup_c_ifeval_large_drop"] = bool(soup_ife and soup_ife["diff_pp"] <= -10.0)
    return out


def ship_scale(run_dir: Path, base_ifeval: Path, base_gsm8k_train: Path) -> dict[str, Any]:
    """Amendment 4: the largest strength whose IFEval CI low > -10 pp and GSM8K-train >= base - 0.05 ships."""
    ife_base = json.loads(base_ifeval.read_text(encoding="utf-8"))
    gsm_base = json.loads(base_gsm8k_train.read_text(encoding="utf-8"))["summary"]["gsm8k_acc"]
    table = []
    for tag in ("s050", "s025"):
        ife = compare_gsm8k(ife_base, *_load([run_dir / f"ifeval_sft_v3_{tag}.json"]))
        gsm = json.loads((run_dir / f"gsm8k_train_sft_v3_{tag}.json").read_text(encoding="utf-8"))["summary"]["gsm8k_acc"]
        table.append({"strength": tag, "ifeval": ife, "gsm8k_train_acc": gsm,
                      "passes": ife["diff_ci95_pp"][0] > -10.0 and gsm >= gsm_base - 0.05})
    ship = next((r["strength"] for r in table if r["passes"]), None)
    return {"base_gsm8k_train_acc": gsm_base, "table": table, "ship": ship or "none: model withdrawn"}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--kind", choices=["gkb", "kb", "gsm8k", "ifeval"], required=True)
    c.add_argument("--a", type=Path, nargs="+", required=True, help="Reference runs (the base model), one per seed")
    c.add_argument("--b", type=Path, nargs="+", required=True, help="Compared runs, one per seed")
    c.add_argument("--skip-first", type=int, default=0, help="GSM8K only: leave out the first N items")
    s = sub.add_parser("select")
    s.add_argument("--dev-dir", type=Path, required=True)
    s.add_argument("--base-gsm8k", type=Path, required=True)
    v3 = sub.add_parser("select-v3")
    v3.add_argument("--ood2-dir", type=Path, required=True, help="ood2_{base,<candidate>}_s{seed}.json files")
    v3.add_argument("--dev-dir", type=Path, required=True, help="the dev-selection results (GSM8K-train guard)")
    ex = sub.add_parser("ship-explore")
    ex.add_argument("--run-dir", type=Path, required=True)
    ex.add_argument("--base-gsm8k", type=Path, required=True)
    sc = sub.add_parser("ship-scale")
    sc.add_argument("--run-dir", type=Path, required=True)
    sc.add_argument("--base-ifeval", type=Path, required=True)
    sc.add_argument("--base-gsm8k-train", type=Path, required=True)
    for p in (c, s, v3, ex, sc):
        p.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.cmd == "select":
        res = select(args.dev_dir, args.base_gsm8k)
    elif args.cmd == "ship-scale":
        res = ship_scale(args.run_dir, args.base_ifeval, args.base_gsm8k_train)
    elif args.cmd == "ship-explore":
        res = ship_explore(args.run_dir, args.base_gsm8k)
    elif args.cmd == "select-v3":
        res = select_v3(args.ood2_dir, args.dev_dir)
    elif args.kind in ("gsm8k", "ifeval"):
        res = compare_gsm8k(*_load(args.a), *_load(args.b), skip_first=args.skip_first)
    else:
        res = compare_tasks(_load(args.a), _load(args.b), args.kind)
    text = json.dumps(res, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
