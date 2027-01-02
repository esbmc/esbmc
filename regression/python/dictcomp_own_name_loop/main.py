def count(words: dict[str, int], rounds: int) -> int:
    for _ in range(rounds):
        words = {w: n + 1 for w, n in words.items()}
    return words["a"]


assert count({"a": 1, "b": 5}, 2) == 3
