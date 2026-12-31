# #13444: a from import runs the call at the module level of its module.
from lib import x

assert x == 1
