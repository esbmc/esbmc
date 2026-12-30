def where(text: str, part: str) -> int:
    return text.find(part)


def last(text: str, part: str) -> int:
    return text.rfind(part)


def between(text: str, part: str, start: int, end: int) -> int:
    return text.find(part, start, end)


def last_between(text: str, part: str, start: int, end: int) -> int:
    return text.rfind(part, start, end)


def times(text: str, part: str) -> int:
    return text.count(part)


assert where('éa€b', 'b') == 3 and where('éa', 'x') == -1
assert last('éaéa', 'a') == 3 and last('éa', '') == 2
assert between('éaéa', 'a', 2, 4) == 3 and between('éa', 'a', 0, 1) == -1
assert between('éa', '', 3, 3) == -1 and between('éaé', 'é', -1, 3) == 2
assert last_between('éaéa', 'é', 0, 2) == 0
assert times('éa', '') == 3 and times('éaé', 'é') == 2

word = 'éaéa'
assert word.find('a') == 1 and word.index('a') == 1 and word.rindex('é') == 2
assert word.count('') == 5 and word.count('a', 2) == 1

assert 'é'.center(3) == ' é ' and 'é'.ljust(2) == 'é '
assert 'é'.rjust(3, '-') == '--é' and 'é'.zfill(2) == '0é'
