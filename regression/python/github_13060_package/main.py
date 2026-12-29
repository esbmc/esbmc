# A def named like a builtin is what a call through its submodule runs (#13060).
import pkg.sub

assert pkg.sub.abs(-3) == 7
