# #13182: a call through a module's alias of a def types its parameter.
import lib
from lib import f

assert f(2.5) == 1.25
assert lib.f(0.5) == 0.25
