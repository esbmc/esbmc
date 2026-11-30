int nondet_int();
int main()
{
  int n = nondet_int();
  __ESBMC_assume(n > 0 && n < 4);
  int a[n][3];
  int k = nondet_int();
  __ESBMC_assume(k >= 0 && k < n);
  __ESBMC_assert(a[k][1] != 5, "a");
  return 0;
}
