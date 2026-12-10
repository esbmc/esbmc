def find_substring(words: list[str], sub: str) -> bool:
    for w in words:
        if sub in w:
            return True
    return False


x: list[str] = nondet_list()
y: str = nondet_str()
find_substring(x, y)

d: dict[str, int] = nondet_dict(2)
for k in d:
    assert isinstance(k, str)
