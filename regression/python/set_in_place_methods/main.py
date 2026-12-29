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

a.difference_update(a)
assert len(alias) == 0
