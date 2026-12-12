"""CPU checks that the frozen splits stay frozen: pytest competition/ft_meta/test_frozen_splits.py"""

from __future__ import annotations

from pathlib import Path

from competition.ft_meta.tasks import (
    generate_benchmark_splits,
    generate_dev_tasks,
    generate_test_tasks,
    load_tasks_jsonl,
)

DATA = Path(__file__).parent / "data"


def _train_fps() -> frozenset[str]:
    lines = (DATA / "train_fingerprints.txt").read_text(encoding="utf-8").splitlines()
    return frozenset(ln for ln in lines if ln and not ln.startswith("#"))


def _dicts(tasks: list) -> list[dict]:
    return [t.to_dict() for t in tasks]


def test_suites_match_frozen_files() -> None:
    train = _train_fps()
    canonical = generate_benchmark_splits()[1]
    test = generate_test_tasks(exclude_fps=train)
    assert _dicts(test[:48]) == _dicts(load_tasks_jsonl(DATA / "eval_ood3_frozen.jsonl"))
    assert _dicts(test[48:96]) == _dicts(load_tasks_jsonl(DATA / "eval_ood2_frozen.jsonl"))
    assert _dicts(test[96:]) == _dicts(canonical[:30])  # eval_id: unchanged canonical items
    dev = generate_dev_tasks(exclude_fps=train)
    assert _dicts(dev[:65]) == _dicts(load_tasks_jsonl(DATA / "dev_split.jsonl"))
    assert _dicts(dev[65:]) == _dicts(canonical[30:])  # eval_ood: unchanged canonical items, now dev


def test_splits_are_disjoint() -> None:
    train = _train_fps()
    test = {t.fingerprint for t in generate_test_tasks(exclude_fps=train)}
    dev = {t.fingerprint for t in generate_dev_tasks(exclude_fps=train)}
    assert len(test) == 126 and len(dev) == 95
    assert not test & train and not dev & train and not test & dev


def test_fresh_seed_avoids_training_fingerprints() -> None:
    train = _train_fps()
    fresh = generate_test_tasks(task_seed=777, exclude_fps=train)
    assert len(fresh) == 126 and not {t.fingerprint for t in fresh} & train
