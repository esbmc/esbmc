def check(word: str, items: list[int], counts: dict[int, int]) -> None:
    assert len(word) in {2, 3}
    assert len(word) in [2, 3]
    assert len(word) in [2.0, 3.0]
    assert len(items) in counts
    assert len(items) not in {3, 4}
    assert items.index(len(word)) == 1
    assert items.count(len(word)) == 1


def sizes(words: list[str]) -> list[int]:
    result = [0]
    for word in words:
        result.append(len(word))
    return result


check("ab", [1, 2], {2: 5})
found = sizes(["ab", "c"])
assert 2 in found
assert found.index(1) == 2
