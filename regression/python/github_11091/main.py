# Counter.items() and Counter.keys() exist, so reading them raises no
# AttributeError (#11091).
from collections import Counter


def unique(lst: list[int]) -> list[int]:
    count = Counter(lst)
    return [num for num, freq in count.items() if freq == 1]


c = Counter()
c["a"] = 2
for k, v in c.items():
    assert k == "a"
    assert v == 2
assert len(c.keys()) == 1
assert unique([]) == []
