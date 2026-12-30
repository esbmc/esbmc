def drop(seen: set, gone: set) -> None:
    seen.difference_update(gone)


a = {1, 2, 3, 4}
alias = a
drop(a, {1, 9})
assert a == {2, 3, 4} and len(alias) == 3

a.intersection_update({2, 3, 7})
assert alias == {2, 3}

a.symmetric_difference_update({3, 5})
assert alias == {2, 5}

# The argument can be any iterable, and can repeat an item.
a.symmetric_difference_update([3, 3, 5])
assert alias == {2, 3} and len(alias) == 2
assert len(a.symmetric_difference([4, 4])) == 3
gone = (3, 9)
a.difference_update(gone)
assert alias == {2}

a.difference_update(a)
assert len(alias) == 0

# The items of a str are its characters.
letters = {"x", "w"}
letters.difference_update("xy")
assert letters == {"w"}
word = "abb"
letters.symmetric_difference_update(word)
assert letters == {"w", "a", "b"}
assert letters.difference("bw") == {"a"}

# The items of a dict are its keys.
prices = {2: 30, 4: 50}
numbers = {1, 2}
numbers.symmetric_difference_update(prices)
assert numbers == {1, 4}
