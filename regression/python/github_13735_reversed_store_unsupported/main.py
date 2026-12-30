items = [1, 2]
iterator = reversed(items)
items[0] = 9
assert list(iterator) == [2, 9]
