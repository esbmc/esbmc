extern int __VERIFIER_nondet_int(void);
/* check returns a value, so it is not known to only check: the claim after the
   loop is not restated and the step cannot prove it. */
int check(unsigned int x)
{
  __ESBMC_assert(x % 2 == 0, "x stays even");
  return 1;
}
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_int())
    x += 2;
  check(x);
  return 0;
}
