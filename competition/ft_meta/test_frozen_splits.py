"""CPU checks that the frozen splits stay frozen: pytest competition/ft_meta/test_frozen_splits.py"""

from __future__ import annotations

import hashlib
from pathlib import Path

from competition.ft_meta.tasks import (
    generate_benchmark_splits,
    generate_dev_tasks,
    generate_test_tasks,
    load_tasks_jsonl,
)

DATA = Path(__file__).parent / "data"
# Fingerprints of the 60 canonical test items every earlier result was measured on.
CANONICAL_60_SHA256 = hashlib.sha256("".join(t.fingerprint for t in generate_benchmark_splits()[1]).encode()).hexdigest()


def _train_fps() -> frozenset[str]:
    lines = (DATA / "train_fingerprints.txt").read_text(encoding="utf-8").splitlines()
    return frozenset(ln for ln in lines if ln and not ln.startswith("#"))


def test_test_suite_keeps_canonical_items_and_matches_frozen_ood2() -> None:
    test = generate_test_tasks(exclude_fps=_train_fps())
    assert hashlib.sha256("".join(t.fingerprint for t in test[:60]).encode()).hexdigest() == CANONICAL_60_SHA256
    assert [t.to_dict() for t in test[60:]] == [t.to_dict() for t in load_tasks_jsonl(DATA / "eval_ood2_frozen.jsonl")]


def test_dev_split_matches_frozen_file_and_is_disjoint() -> None:
    train = _train_fps()
    test = {t.fingerprint for t in generate_test_tasks(exclude_fps=train)}
    dev = generate_dev_tasks(exclude_fps=train | test)
    assert [t.to_dict() for t in dev] == [t.to_dict() for t in load_tasks_jsonl(DATA / "dev_split.jsonl")]
    fps = {t.fingerprint for t in dev}
    assert not fps & train and not fps & test and not test & train


def test_fresh_seed_avoids_training_fingerprints() -> None:
    train = _train_fps()
    fresh = generate_test_tasks(task_seed=777, exclude_fps=train)
    assert len(fresh) == 84 and not {t.fingerprint for t in fresh} & train
