// __builtin_trap is noreturn: code after it must be unreachable.
int nondet_int();
int main()
{
  int x = nondet_int();
  if (x < 0)
  {
    __builtin_trap();
    __builtin_unreachable();
  }
  __ESBMC_assert(x >= 0, "x is non-negative");
  return 0;
}
