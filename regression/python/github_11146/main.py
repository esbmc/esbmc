# A step-less slice of an array.array reads and assigns a copy of its
# elements (#11146).
from array import array

v = array('d', [1.0, 2.0])
w = array('d')
w[:] = v[:]
assert len(w) == 2
assert w[1] == 2.0
w[0] = 9.0
assert v[0] == 1.0

a = array('i', [1, 2, 3, 4])
a[1:-1] = array('i', [7, 8, 9])
assert len(a) == 5
assert a[3] == 9
tail = a[-2:]
assert tail[1] == 4
