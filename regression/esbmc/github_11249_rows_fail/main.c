int nondet_int();
int main()
{
  int a[2][3];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 3; j++)
      __ESBMC_assume(a[i][j] == 10 * i + j);
  int k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 3);
  __ESBMC_assert(a[1][k] != 11, "a");
  return 0;
}
