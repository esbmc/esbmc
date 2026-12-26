assert len({1, 1.0}) == 1
assert len({1, True}) == 1
assert len({0, False, 0.0}) == 1
assert len({1, "1"}) == 2
assert {1, 2} - {2.0} == {1}
assert {1, 2} & {2.0} == {2}
assert {1, 2} & {2.5} == set()
assert {1, 2} | {2.0} == {1, 2}
assert {1, 2} ^ {2.0} == {1}
assert {1, 2} == {1.0, 2.0}
assert {"a", 1} == {1.0, "a"}
assert {1, 2}.issubset({1.0, 2.0, 3.0})
assert isinstance(list({1, 1.0})[0], int)
