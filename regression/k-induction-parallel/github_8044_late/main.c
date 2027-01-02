unsigned nondet_uint(void);
int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n <= 1);
  unsigned x = nondet_uint();
  for (unsigned i = 0; i < n; i++)
    x = x / 2;
  __ESBMC_assert(n == 0 || x <= 2147483647u, "half of x");
  return 0;
}
