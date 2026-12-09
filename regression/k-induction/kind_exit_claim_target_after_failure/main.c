extern int __VERIFIER_nondet_int(void);
void check(unsigned int x)
{
  if (x < 5)
    goto L;
  __ESBMC_assert(0, "fails");
L:
  __ESBMC_assume(0);
}
/* The ASSUME after the failing claim is also reached by the jump for x < 5,
   so restating check at the head would cut those iterations off. */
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
