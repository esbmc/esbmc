int nondet_int();
int main()
{
  int a[2][2][3];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++)
      for (int l = 0; l < 3; l++)
        __ESBMC_assume(a[i][j][l] == 100 * i + 10 * j + l);
  int k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 3);
  __ESBMC_assert(a[1][1][k] != 112, "a");
  return 0;
}
