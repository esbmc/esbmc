# A def named like a builtin is what a call through its module runs (#13060).
import lib

assert lib.abs(-3) == 3
