"""Parallel Modal GPU verification fleet for GlimmerKernelBench (Triton compile + accuracy + CUDA speedup).

Verifies batches of (KernelTask, candidate_response) pairs across parallel Modal GPU containers in isolated
subprocesses. Used both for filtering Nebius-generated SFT trajectories, scoring Offline GRPO rollouts,
and evaluating base vs post-trained Muse-Glimmer-30B checkpoints.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

APP_NAME = "halo-ft-meta-verifier"
app = modal.App(APP_NAME)

FT_META_DIR = Path(__file__).resolve().parent

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/opt/ft_meta_pkg"})
    .add_local_dir(FT_META_DIR, remote_path="/opt/ft_meta_pkg/competition/ft_meta")
)


@app.function(
    image=image,
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=900,
    max_containers=20,
    include_source=False,
)
def verify_batch_remote(
    items: list[tuple[dict[str, Any], str]],
    bench_iters: int = 25,
    timeout_s: int = 35,
) -> list[dict[str, Any]]:
    """Verify a chunk of (task_dict, response_text) pairs sequentially on one GPU container."""
    import sys

    if "/opt/ft_meta_pkg" not in sys.path:
        sys.path.insert(0, "/opt/ft_meta_pkg")

    from competition.ft_meta.tasks import KernelTask
    from competition.ft_meta.verifier import verify_kernel_on_gpu

    results: list[dict[str, Any]] = []
    for task_dict, resp in items:
        task = KernelTask.from_dict(task_dict)
        res = verify_kernel_on_gpu(task, resp, timeout_s=timeout_s, bench_iters=bench_iters)
        results.append(res.to_dict())
    return results


def verify_many_on_modal(
    items: list[tuple[dict[str, Any], str]],
    *,
    chunk_size: int = 12,
    bench_iters: int = 25,
    timeout_s: int = 35,
) -> list[dict[str, Any]]:
    """Fan out verification across up to 16 parallel Modal L40S GPU containers and return results in order."""
    if not items:
        return []
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    flat: list[dict[str, Any]] = []
    with app.run():
        for chunk_res in verify_batch_remote.map(
            chunks,
            kwargs={"bench_iters": bench_iters, "timeout_s": timeout_s},
        ):
            flat.extend(chunk_res)
    return flat
