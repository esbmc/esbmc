int nondet_int(void);

int main(void)
{
  int lock = nondet_int(), other = nondet_int(), error = 0;
  __ESBMC_assume(lock >= 1 && lock <= 2);
  __ESBMC_assume(other >= 1 && other <= 2);
  if (lock == 0 || other == 0)
    error = 1;
  __ESBMC_assert(error == 0, "the branch is not taken");
  return 0;
}
