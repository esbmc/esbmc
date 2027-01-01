from collections import Counter


def find_duplicate(list):
    """numpy._core.records.find_duplicate"""
    return [item for item, counts in Counter(list).items() if counts > 1]


duplicates = find_duplicate(["x"])
assert len(duplicates) == 1
