from cardvision.datasets.duplicates import duplicate_groups, rule_pairs


def test_rule_pairs_requires_same_label_and_one_of_thresholds():
    verified = {
        "orig": [(0, 1, 8, 40.0),    # bliskie pikselowo
                 (1, 2, 2, 200.0),   # przeskalowana kopia: daleko pikselowo, bliski pHash
                 (2, 3, 8, 200.0),   # ani jedno, ani drugie
                 (3, 4, 0, 5.0)],    # różne etykiety
        "flip": [(5, 6, 6, 90.0)],   # kopia przez odbicie
    }
    labels = ["A", "A", "A", "A", "B", "C", "C"]
    pairs = rule_pairs(verified, labels, max_pixel=150, max_phash=4)
    assert sorted((i, j) for i, j, _ in pairs) == [(0, 1), (1, 2), (5, 6)]


def test_duplicate_groups():
    verified = {"orig": [(0, 1, 0, 10.0)], "flip": []}
    groups = duplicate_groups(3, verified, ["A", "A", "A"], 150, 4)
    assert groups[0] == groups[1] != groups[2]
