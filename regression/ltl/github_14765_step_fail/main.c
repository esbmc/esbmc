/* x is even, which the inductive step does not know, so it cannot prove the
   first assertion and checks no property. */
unsigned nondet_uint(void);

int main(void)
{
  unsigned x = nondet_uint();
  __ESBMC_assume(x == 0 || x == 2);
  while (nondet_uint())
  {
    x += 2;
    __ESBMC_assert(x != 81, "guard");
    __ESBMC_assert(x != 80, "LTL_BAD");
  }
  return 0;
}
