int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n == 1500 || n == 1501);
  char a[2][n];
  __ESBMC_assert(a[1][1400] < 5 || a[1][1400] > 6, "constant rows");
  return 0;
}
