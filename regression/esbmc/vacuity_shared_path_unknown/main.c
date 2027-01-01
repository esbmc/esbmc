/* Only the claims after the contradiction are vacuous. */
int nondet_int();

int main()
{
  int x = nondet_int();
  int y = nondet_int();
  __ESBMC_assert(x == y || x != y || x > 3, "before");
  __ESBMC_assume(x > 0 && y > x);
  __ESBMC_assert(y > 1, "between");
  __ESBMC_assume(y < x);
  __ESBMC_assert(x > 7, "after");
  __ESBMC_assert(y > 7, "last");
  return 0;
}
