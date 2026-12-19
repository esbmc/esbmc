/* #12419: contradictory assumes make the claim unreachable; the solver must
 * not be blamed. */
int nondet_int(void);
int main(void)
{
  int a = nondet_int();
  __ESBMC_assume(a > 5);
  __ESBMC_assume(a < 3);
  __ESBMC_assert(a == 100, "never reached");
  return 0;
}
