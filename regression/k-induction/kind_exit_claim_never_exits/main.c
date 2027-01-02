extern int __VERIFIER_nondet_int(void);
/* The exit test is never true, so P is unreachable and the base case never
   checks it: restated at the head it would contradict Q and make the step
   vacuous. */
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_int() | 1)
  {
    __ESBMC_assert(x < 10, "Q");
    x++;
  }
  __ESBMC_assert(x >= 100, "P");
  return 0;
}
