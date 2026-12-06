# Counter.items() yields the recorded count (#11091).
from collections import Counter

c = Counter()
c["a"] = 2
for k, v in c.items():
    assert v == 3
