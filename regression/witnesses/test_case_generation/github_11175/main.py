# #11175: the violated assertion is in the module, not in dec, so a test
# that only calls dec(4) passes; the generated test replays the module.
from lib import dec

x = nondet_int()
__ESBMC_assume(x >= 0 and x <= 10)
assert dec(x) != 3
