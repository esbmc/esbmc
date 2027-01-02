def count_lengths(words: list[str]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for word in words:
        counts[len(word)] = counts.get(len(word), 0) + 1
    return counts


def describe(items: list[int]) -> dict[str, int]:
    return {"size": len(items)}


counts = count_lengths(["ab", "c", "de"])
assert len(counts) == 2
assert counts[2] == 2
assert counts[1] == 1
assert describe([1, 2]) == {"size": 2}
assert describe([1, 2])["size"] == 2
