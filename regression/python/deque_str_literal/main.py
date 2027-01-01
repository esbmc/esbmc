from collections import deque

d = deque('ab')
assert len(d) == 2 and d[0] == 'a'
