/* esbmc/esbmc#14400: f(3) is 3, but the bound cuts the recursion before
   that at k = 1, so the run does not pass the claim. */
int nondet_int(void);
int f(int n)
{
  if (n <= 0)
    return 0;
  __ESBMC_assert(n != 1, "n is not 1");
  return 1 + f(n - 1);
}
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n >= 0 && n <= 3);
  __ESBMC_assert(f(n) != 3, "f(n) is not 3");
  return 0;
}
