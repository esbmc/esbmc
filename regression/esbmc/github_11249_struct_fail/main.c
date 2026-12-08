struct s { int c; int a[2][3]; };
int nondet_int();
int main()
{
  struct s v[2];
  for (int q = 0; q < 2; q++)
  {
    for (int i = 0; i < 2; i++)
      for (int j = 0; j < 3; j++)
        __ESBMC_assume(v[q].a[i][j] == 100 * q + 10 * i + j);
    __ESBMC_assume(v[q].c == 5);
  }
  int k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 2);
  __ESBMC_assert(v[k].a[1][1] != 111, "a");
  return 0;
}
