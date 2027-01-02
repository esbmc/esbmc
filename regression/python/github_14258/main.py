held = [(1, 0.0)]
assert held == [(1, -0.0)]
assert (1, -0.0) in held
assert held.count((1, -0.0)) == 1
assert {(1, 0.0)} == {(1, -0.0)}
assert {1: (1, 0.0)} == {1: (1, -0.0)}
assert [("ab", 0.0)] == [("ab", -0.0)]
assert [(1, 0.0)] != [(1, 0.5)]
