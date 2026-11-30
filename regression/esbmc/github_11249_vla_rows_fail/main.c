int nondet_int();
int main()
{
  int n = nondet_int();
  __ESBMC_assume(n > 1 && n < 4);
  int a[n][n];
  int k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 2);
  __ESBMC_assert(a[1][k] != 5, "a");
  return 0;
}
