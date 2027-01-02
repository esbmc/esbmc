int nondet_int();
int main()
{
  int a[40][40];
  for (int i = 0; i < 40; i++)
    for (int j = 0; j < 40; j++)
      __ESBMC_assume(a[i][j] == 100 * i + j);
  int k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 40);
  __ESBMC_assert(a[39][k] != 3938, "a");
  return 0;
}
