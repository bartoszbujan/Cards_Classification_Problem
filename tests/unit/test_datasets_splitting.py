import json
import random
from collections import Counter
from pathlib import Path

import pytest

from cardvision.datasets.splitting import (
    assign_groups,
    covers_all,
    search_group_split,
    stratified_group_split,
    train_subset,
)

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def test_assign_groups_follows_ratios():
    sizes = {g: 1 for g in range(100)}
    split_of = assign_groups(sizes, RATIOS, random.Random(0))
    assert Counter(split_of.values()) == {"train": 70, "val": 15, "test": 15}


def test_assign_groups_does_not_favour_large_groups_for_train():
    # 10 par i 80 pojedynczych obrazów: przy porządku od największych wszystkie pary
    # trafiałyby do train
    sizes = {g: 2 for g in range(10)} | {g: 1 for g in range(10, 90)}
    hits = Counter()
    for seed in range(20):
        split_of = assign_groups(sizes, RATIOS, random.Random(seed))
        hits.update(split_of[g] for g in range(10))
    assert hits["val"] + hits["test"] > 0


def test_stratified_split_keeps_groups_together_and_classes_everywhere():
    labels = [c for c in "AB" for _ in range(40)]
    groups = [k // 2 for k in range(80)]  # pary kopii w obrębie klasy
    split_of = stratified_group_split(groups, labels, RATIOS, seed=1)
    for g in set(groups):
        assert len({s for gg, s in zip(groups, split_of) if gg == g}) == 1
    for c in "AB":
        assert {s for lab, s in zip(labels, split_of) if lab == c} == set(RATIOS)


def test_stratified_split_is_reproducible():
    labels = ["A"] * 30
    groups = list(range(30))
    assert (stratified_group_split(groups, labels, RATIOS, 5)
            == stratified_group_split(groups, labels, RATIOS, 5))


def test_stratified_split_rejects_mixed_group():
    with pytest.raises(ValueError):
        stratified_group_split([0, 0], ["A", "B"], RATIOS, 0)


def test_covers_all_reports_missing():
    missing = covers_all(["train", "val"], [{"A", "B"}, {"A"}], {"A", "B"})
    assert missing == {"val": ["B"]}


def test_search_group_split_finds_full_coverage():
    # 20 grup po 5 obrazów, każda grupa zawiera obie klasy
    groups = [g for g in range(20) for _ in range(5)]
    classes = [{"A", "B"}] * len(groups)
    split_of, attempt = search_group_split(groups, classes, {"A", "B"}, RATIOS, 0, 100, 0.05)
    assert covers_all(split_of, classes, {"A", "B"}) == {}
    assert set(split_of) == set(RATIOS)


def test_search_group_split_fails_when_impossible():
    groups = [0, 1, 2]
    classes = [{"A"}, {"B"}, {"C"}]
    with pytest.raises(RuntimeError):
        search_group_split(groups, classes, {"A", "B", "C"}, RATIOS, 0, 50, 0.05)


def test_train_subset_keeps_groups_and_classes():
    entries = [{"file": f"{lab}{i}", "label": lab, "group": g * 100 + i // 2}
               for g, lab in enumerate("AB") for i in range(80)]
    subset = train_subset(entries, 0.25, seed=1)
    assert Counter(e["label"] for e in subset) == {"A": 20, "B": 20}
    assert all(n == 2 for n in Counter(e["group"] for e in subset).values())
    assert subset == train_subset(entries, 0.25, seed=1) != train_subset(entries, 0.25, seed=2)
    with pytest.raises(ValueError, match="Udział"):
        train_subset(entries, 1.0, seed=1)


def test_repository_subset_matches_full_split():
    folder = Path(__file__).resolve().parents[2] / "data" / "splits"
    full, part = (json.loads((folder / f"classification_{v}.json").read_text(encoding="utf-8"))
                  for v in ("v1", "v1_train25"))
    assert all(part["splits"][s] == full["splits"][s] for s in ("val", "test"))
    chosen = {e["file"] for e in part["splits"]["train"]}
    assert chosen < {e["file"] for e in full["splits"]["train"]}
    rest = {e["group"] for e in full["splits"]["train"] if e["file"] not in chosen}
    assert not rest & {e["group"] for e in part["splits"]["train"]}
    assert len({e["label"] for e in part["splits"]["train"]}) == 52
