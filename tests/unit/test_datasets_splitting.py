import random
from collections import Counter

import pytest

from cardvision.datasets.splitting import (
    assign_groups,
    covers_all,
    search_group_split,
    stratified_group_split,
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
