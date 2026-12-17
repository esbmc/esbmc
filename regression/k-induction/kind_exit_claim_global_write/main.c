extern int __VERIFIER_nondet_int(void);
unsigned int x;
/* Asserts, then resets x: restated at the head, the reset would keep x below
   100 on every iteration and prove the loop's claim, which fails at 100. */
void check(void)
{
  __ESBMC_assert(x == x, "trivial");
  x = 0;
}
int main(void)
{
  x = 0;
  while (__VERIFIER_nondet_int())
  {
    x++;
    __ESBMC_assert(x < 100, "x stays below 100");
  }
  check();
  return 0;
}
