# A class read before the rebinding stays the class of the first import.
from one import C

r = C.mk()
from two import C

assert r != 5
