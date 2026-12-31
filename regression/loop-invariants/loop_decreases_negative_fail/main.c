int main()
{
  int i = nondet_int();
  __ESBMC_assume(i < 10);
  __ESBMC_loop_invariant(i < 10);
  __ESBMC_loop_decreases(i);
  while (i > -5)
    i--;
  return 0;
}
