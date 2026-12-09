extern int __VERIFIER_nondet_int(void);
/* Asserts, then assumes: restated at the head, the assumption would cut every
   iteration with x >= 5 and prove the loop's claim, which fails at x == 100. */
void check(unsigned int x)
{
  __ESBMC_assert(x == x, "trivial");
  __ESBMC_assume(x < 5);
}
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_int())
  {
    x++;
    __ESBMC_assert(x < 100, "x stays below 100");
  }
  check(x);
  return 0;
}
