extern int __VERIFIER_nondet_int(void);
/* report has no body, so check is not known to only check: the claim after the
   loop is not restated and the step cannot prove it. */
extern void report(unsigned int);
void check(unsigned int x)
{
  report(x);
  __ESBMC_assert(x % 2 == 0, "x stays even");
}
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_int())
    x += 2;
  check(x);
  return 0;
}
