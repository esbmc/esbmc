# Assigning to w[:] replaces every element of w (#11146).
from array import array

v = array('d', [1.0, 2.0])
w = array('d', [5.0, 6.0, 7.0])
w[:] = v[:]
assert len(w) == 3
