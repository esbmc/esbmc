log: list[int] = []


def number(value: int) -> int:
    log.append(value)
    return value


text = "{} {n}".format(number(1), n=number(2))
assert log == [1, 2]
text = "{}".format(3, number(4))
assert text == "3"
assert log == [1, 2, 4]
