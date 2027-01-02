from collections import deque

d = deque([1, 2])
assert hasattr(d, "append")
assert not hasattr(d, "sort")
s = {1, 2}
assert not hasattr(s, "append")
