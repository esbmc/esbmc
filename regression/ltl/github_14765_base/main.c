/* Only the inductive step gets past the first assertion, which guards the two
   prefix assertions, so the base case checks no property. */
unsigned nondet_uint(void);

int main(void)
{
  unsigned i = 0, a = 0;
  while (nondet_uint())
  {
    __ESBMC_assert(i == 1, "guard");
    __ESBMC_assert(a < 10, "LTL_BAD");
    __ESBMC_assert(i == 1, "LTL_FAILING");
    i = 1;
    a = (a + 1) % 10;
  }
  return 0;
}
