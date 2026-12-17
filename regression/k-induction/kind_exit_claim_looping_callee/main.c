extern int __VERIFIER_nondet_int(void);
/* check spins forever once x >= 5: restated at the head, it would cut every
   such iteration and prove the loop's claim, which fails at x == 100. */
void check(unsigned int x)
{
  while (x >= 5)
    ;
  __ESBMC_assert(x == x, "trivial");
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
