"""Instruction-following guard: an IFEval-style sample, base vs a trained model.

Takes the first --n prompts of `google/IFEval` whose every instruction is one of the checks below
(re-implementations of IFEval's own rules for those instruction ids; checks that need a sentence splitter
or language detection are left out), generates greedily, and scores strict prompt-level accuracy: a prompt
passes when all of its instructions pass on the raw response.

    python -m competition.ft_meta.ifeval_guard [--adapter <dir>] --n 100 --out /tmp/ifeval.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

from competition.ft_meta.eval import _generate_batch, _load_model_and_tokenizer, gpu_name


def _relation(count: int, n: int, relation: str) -> bool:
    return count < n if relation == "less than" else count >= n


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def _no_comma(r: str, _: dict) -> bool:
    return "," not in r


def _lowercase(r: str, _: dict) -> bool:
    return r == r.lower()


def _capital(r: str, _: dict) -> bool:
    return r == r.upper()


def _bullets(r: str, kw: dict) -> bool:
    n = len(re.findall(r"^\s*\*[^\*].*$", r, re.M)) + len(re.findall(r"^\s*-.*$", r, re.M))
    return n == kw["num_bullets"]


def _json(r: str, _: dict) -> bool:
    s = r.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON").removeprefix("```").removesuffix("```").strip()
    try:
        json.loads(s)
    except ValueError:
        return False
    return True


def _title(r: str, _: dict) -> bool:
    return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", r))


def _postscript(r: str, kw: dict) -> bool:
    marker = kw["postscript_marker"].strip()
    pattern = r"\s*p\.\s?p\.?\s?s.*$" if marker.lower() == "p.p.s" else (r"\s*p\.\s?s\..*$" if marker.lower() == "p.s." else r"\s*" + re.escape(marker.lower()) + r".*$")
    return bool(re.findall(pattern, r.lower(), re.M))


def _quotation(r: str, _: dict) -> bool:
    s = r.strip()
    return len(s) > 1 and s[0] == '"' and s[-1] == '"'


def _end(r: str, kw: dict) -> bool:
    return r.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())


def _existence(r: str, kw: dict) -> bool:
    return all(re.search(re.escape(k), r, re.I) for k in kw["keywords"])


def _forbidden(r: str, kw: dict) -> bool:
    return not any(re.search(r"\b" + re.escape(w) + r"\b", r, re.I) for w in kw["forbidden_words"])


def _frequency(r: str, kw: dict) -> bool:
    return _relation(len(re.findall(re.escape(kw["keyword"]), r, re.I)), kw["frequency"], kw["relation"])


def _letters(r: str, kw: dict) -> bool:
    return _relation(r.lower().count(kw["letter"].lower()), kw["let_frequency"], kw["let_relation"])


def _num_words(r: str, kw: dict) -> bool:
    return _relation(len(_words(r)), kw["num_words"], kw["relation"])


def _paragraphs(r: str, kw: dict) -> bool:
    parts = re.split(r"\s?\*\*\*\s?", r)
    if any(not p.strip() for i, p in enumerate(parts) if 0 < i < len(parts) - 1):
        return False
    return len([p for p in parts if p.strip()]) == kw["num_paragraphs"]


def _highlights(r: str, kw: dict) -> bool:
    n = len([h for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip()])
    n += len([h for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.removeprefix("**").removesuffix("**").strip()])
    return n >= kw["num_highlights"]


def _placeholders(r: str, kw: dict) -> bool:
    return len(re.findall(r"\[.*?\]", r)) >= kw["num_placeholders"]


def _sections(r: str, kw: dict) -> bool:
    sections = re.split(r"\s?" + re.escape(kw["section_spliter"]) + r"\s?\d+\s?", r)
    return len(sections) - 1 >= kw["num_sections"]


CHECKS = {
    "punctuation:no_comma": _no_comma,
    "change_case:english_lowercase": _lowercase,
    "change_case:english_capital": _capital,
    "detectable_format:number_bullet_lists": _bullets,
    "detectable_format:json_format": _json,
    "detectable_format:title": _title,
    "detectable_content:postscript": _postscript,
    "startend:quotation": _quotation,
    "startend:end_checker": _end,
    "keywords:existence": _existence,
    "keywords:forbidden_words": _forbidden,
    "keywords:frequency": _frequency,
    "keywords:letter_frequency": _letters,
    "length_constraints:number_words": _num_words,
    "length_constraints:number_paragraphs": _paragraphs,
    "detectable_format:number_highlighted_sections": _highlights,
    "detectable_content:number_placeholders": _placeholders,
    "detectable_format:multiple_sections": _sections,
}


def select_rows(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    return [r for r in rows if all(i in CHECKS for i in r["instruction_id_list"])][:n]


def score(row: dict[str, Any], response: str) -> bool:
    kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]]
    return all(CHECKS[i](response, kw) for i, kw in zip(row["instruction_id_list"], kwargs, strict=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    ap.add_argument("--revision", default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--chat-template", default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = select_rows(list(load_dataset("google/IFEval", split="train")), args.n)
    rev = None if args.revision in ("", "none", "null") else args.revision
    model, tok = _load_model_and_tokenizer(args.model, rev, args.adapter, args.chat_template)
    responses = _generate_batch(
        model, tok, [[{"role": "user", "content": r["prompt"]}] for r in rows],
        max_new_tokens=args.max_new_tokens, temperature=0.0, seed=0, batch_size=args.batch_size,
        reasoning_effort=args.reasoning_effort,
    )
    hits = [int(score(r, resp)) for r, resp in zip(rows, responses, strict=True)]
    summary = {"model": args.model, "adapter": args.adapter, "gpu": gpu_name(), "n": len(rows),
               "prompt_strict_acc": round(sum(hits) / max(1, len(hits)), 4)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "hits": hits, "keys": [r["key"] for r in rows],
                                    "responses": responses}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
