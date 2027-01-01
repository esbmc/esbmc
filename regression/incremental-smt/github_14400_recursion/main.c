/* esbmc/esbmc#14400: the forward condition closes the run, so both
   claims pass. */
int nondet_int(void);
int f(int n)
{
  if (n <= 0)
    return 0;
  __ESBMC_assert(n != 5, "n is not 5");
  return 1 + f(n - 1);
}
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n >= 0 && n <= 3);
  __ESBMC_assert(f(n) != 4, "f(n) is not 4");
  return 0;
}
