int nondet_int(void);

int main(void)
{
  int lock = nondet_int(), other = nondet_int();
  __ESBMC_assume(lock >= 0 && lock <= 2);
  __ESBMC_assume(other >= 0 && other <= 1);
  if (lock != 0)
    __ESBMC_assert(lock >= 1, "the lower end is excluded");
  if (lock != 2)
    __ESBMC_assert(lock <= 1, "the upper end is excluded");
  if (lock != 1)
    __ESBMC_assert(lock <= 1, "an inner value is kept");
  if (lock != other)
    __ESBMC_assert(lock >= 1, "a range excludes nothing");
  return 0;
}
