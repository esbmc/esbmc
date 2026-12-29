# A bool index is not integer-typed, so the list is not lowered to a runtime
# class value and the comparison stays refused.
assert type(2.5) is [int, float][True]
