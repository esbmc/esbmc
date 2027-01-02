def count(word: str) -> int:
    seen = {}
    for c in word:
        seen.setdefault(c, 0)
        seen[c] += 1
    return seen["a"]


assert count("aba") == 3
