"""Recompile every saved kernel with a different tile size on each axis and count what Triton's shape checker rejects.

A kernel that loads an [M, N] tile and stores it as [N, M] without transposing compiles when both tiles are the same
size. With 16 x 32 the shapes no longer broadcast, so the same bug is a compile error. Kernels run through Triton's
frontend only (to TTIR, for sm_90) and never execute, so no GPU is needed. The saved code is model-written: run this
in a container without network access, from the repo root:

    python -m competition.ft_meta.tile_check.tile_check
"""

from __future__ import annotations

import ast
import collections
import importlib.util
import json
import multiprocessing
import re
import signal
import sys
import tempfile
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import JITFunction

from competition.ft_meta.verifier import extract_python_code

ROOT = Path(__file__).resolve().parents[1]
RESULT_GLOBS = ("v3/ood2_*_s*.json", "v3x/ood3_*_s*.json", "v4/ood3_*_s*.json")
TILE_NAME = re.compile(r"^(BLOCK|BLK|TILE|B[A-Z]$)|_BLOCK$")
TARGET = GPUTarget("cuda", 90, 64)
TYPES = {
    torch.float64: "fp64",
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.int64: "i64",
    torch.int32: "i32",
    torch.int16: "i16",
    torch.int8: "i8",
    torch.uint8: "u8",
    torch.bool: "u1",
}
LAUNCH_OPTIONS = ("grid", "warmup", "num_warps", "num_stages", "num_ctas")

record: dict = {}


class FrontendDone(Exception):
    """Raised once TTIR is built, to skip the rest of the compile."""


def compile_error(fn, signature: dict, constexprs: dict) -> str | None:
    try:
        triton.compile(ASTSource(fn=fn, signature=signature, constexprs=constexprs), target=TARGET)
    except FrontendDone:
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def argument_type(value) -> str:
    if isinstance(value, torch.Tensor):
        return "*" + TYPES[value.dtype]
    if isinstance(value, bool):
        return "u1"
    if isinstance(value, int):
        return "i32" if abs(value) < 2**31 else "i64"
    if isinstance(value, float):
        return "fp32"
    raise TypeError(f"unsupported kernel argument {type(value)}")


def compile_instead_of_launch(self, *args, **kwargs) -> None:
    """Stand-in for JITFunction.run: compile with the kernel's own tile sizes, then with distinct ones."""
    for option in LAUNCH_OPTIONS:
        kwargs.pop(option, None)
    bound = self.signature.bind(*args, **kwargs)
    bound.apply_defaults()
    declared = {p.name for p in self.params if p.is_constexpr}
    constexprs = {n: v for n, v in bound.arguments.items() if n in declared or v is None}
    signature = {n: "constexpr" if n in constexprs else argument_type(v) for n, v in bound.arguments.items()}
    tiles = [n for n, v in constexprs.items() if TILE_NAME.search(n) and type(v) is int and v > 1]
    record["launches"] = record.get("launches", 0) + 1
    record["tile_sizes"] = max(record.get("tile_sizes", 0), len(tiles))

    error = compile_error(self, signature, constexprs)
    if error:
        record["original_error"] = error
        return
    if len(tiles) < 2:
        return
    for order in (tiles, tiles[::-1]):
        error = compile_error(self, signature, constexprs | {n: 16 << i for i, n in enumerate(order)})
        if error:
            record.setdefault("distinct_tiles_error", error)


def install_patches() -> None:
    torch.set_num_threads(1)
    add_stages = CUDABackend.add_stages

    def add_frontend_only(self, stages, options, *args, **kwargs):
        add_stages(self, stages, options, *args, **kwargs)
        build_ttir = stages["ttir"]

        def build_and_stop(source, metadata):
            build_ttir(source, metadata)
            raise FrontendDone

        stages.clear()
        stages["ttir"] = build_and_stop

    CUDABackend.add_stages = add_frontend_only
    JITFunction.run = compile_instead_of_launch
    torch.Tensor.is_cuda = property(lambda self: True)
    torch.cuda.synchronize = lambda *args, **kwargs: None


def drop_host_asserts(source: str) -> str:
    """Blank asserts such as ``assert x.is_cuda`` outside kernels; @triton.jit bodies stay as written."""
    lines = source.split("\n")
    for function in ast.parse(source).body:
        if not isinstance(function, ast.FunctionDef) or any("jit" in ast.unparse(d) for d in function.decorator_list):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Assert):
                indent = lines[node.lineno - 1][: node.col_offset]
                lines[node.lineno - 1 : node.end_lineno] = [indent + "pass"] + [""] * (node.end_lineno - node.lineno)
    return "\n".join(lines)


def load_module(name: str, source: str, directory: str):
    path = Path(directory) / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def on_timeout(*_args) -> None:
    raise TimeoutError("60 s")


def check(item: dict) -> dict:
    record.clear()
    signal.signal(signal.SIGALRM, on_timeout)
    signal.alarm(60)
    try:
        with tempfile.TemporaryDirectory() as directory:
            reference = load_module("reference", item["ref_code"], directory)
            candidate = load_module("candidate", drop_host_asserts(item["code"]), directory)
            candidate.triton_fn(*reference.make_inputs(reference.TEST_SHAPES[0], "cpu", seed=100))
    except Exception as exc:
        # Nothing is launched, so host code that reads a kernel's output can fail after the compile was checked.
        record["host_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)
    return {k: item[k] for k in ("run", "task_id", "archetype", "correct")} | dict(record)


def load_items() -> list[dict]:
    """Return every saved kernel that compiled in the original H200 evaluation."""
    references = {}
    for split in ("eval_ood2", "eval_ood3"):
        for line in (ROOT / "data" / f"{split}_frozen.jsonl").read_text().splitlines():
            task = json.loads(line)
            references[task["task_id"]] = task["ref_code"]
    items = []
    for pattern in RESULT_GLOBS:
        for path in sorted((ROOT / "results").glob(pattern)):
            for row in json.loads(path.read_text())["tasks"]:
                if row["compiled"]:
                    items.append(
                        {
                            "run": path.stem,
                            "task_id": row["task_id"],
                            "archetype": row["archetype"],
                            "correct": row["correct"],
                            "code": extract_python_code(row["response"]),
                            "ref_code": references[row["task_id"]],
                        }
                    )
    return items


def summarize(rows: list[dict]) -> dict:
    wrong = [r for r in rows if not r["correct"]]
    correct = [r for r in rows if r["correct"]]
    applicable = [r for r in correct if r.get("tile_sizes", 0) >= 2 and "original_error" not in r]
    families = collections.defaultdict(lambda: {"wrong": 0, "caught": 0})
    for row in wrong:
        families[row["archetype"]]["wrong"] += 1
        families[row["archetype"]]["caught"] += "distinct_tiles_error" in row
    return {
        "triton": triton.__version__,
        "kernels": len(rows),
        "wrong": len(wrong),
        "wrong_caught": sum("distinct_tiles_error" in r for r in wrong),
        "correct": len(correct),
        "correct_with_two_or_more_tile_sizes": len(applicable),
        "correct_rejected": sum("distinct_tiles_error" in r for r in correct),
        "wrong_by_archetype": dict(sorted(families.items())),
    }


def main() -> None:
    items = load_items()
    with multiprocessing.get_context("spawn").Pool(4, install_patches) as pool:
        rows = pool.map(check, items, chunksize=8)
    summary = summarize(rows)
    (Path(__file__).parent / "results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n"
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
