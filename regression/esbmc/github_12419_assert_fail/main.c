/* #12419: same program with consistent assumes; the claim is reachable. */
int nondet_int(void);
int main(void)
{
  int a = nondet_int();
  __ESBMC_assume(a > 5);
  __ESBMC_assume(a < 30);
  __ESBMC_assert(a == 100, "reachable");
  return 0;
}
