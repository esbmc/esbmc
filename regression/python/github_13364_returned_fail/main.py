first = "abc"
second = "xyz"


def same(text: str) -> str:
    return text


kept = same(first)
first, second = second, first
assert kept == "xyz"
