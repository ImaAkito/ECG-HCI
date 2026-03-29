from __future__ import annotations

from dataclasses import asdict, dataclass
import random


@dataclass(frozen=True)
class SubjectSplit:
    train: list[str]
    val: list[str]
    test: list[str]
    seed: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def make_subject_split(
    subject_ids: list[str],
    val_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = 42,
) -> SubjectSplit:
    if len(subject_ids) < 5:
        raise ValueError("Need at least 5 subjects for a meaningful train/val/test split.")
    if val_size <= 0.0 or test_size <= 0.0 or val_size + test_size >= 1.0:
        raise ValueError("val_size and test_size must be positive and sum to less than 1.")

    shuffled = list(subject_ids)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_subjects = len(shuffled)
    n_test = max(1, round(n_subjects * test_size))
    n_val = max(1, round(n_subjects * val_size))
    n_train = n_subjects - n_val - n_test
    if n_train < 1:
        raise ValueError("Split leaves no training subjects.")

    train = sorted(shuffled[:n_train], key=lambda item: int(item[1:]))
    val = sorted(shuffled[n_train : n_train + n_val], key=lambda item: int(item[1:]))
    test = sorted(shuffled[n_train + n_val :], key=lambda item: int(item[1:]))
    return SubjectSplit(train=train, val=val, test=test, seed=seed)

