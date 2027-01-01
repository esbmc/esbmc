int main()
{
  int a[4][3];
  __ESBMC_assert(&a[3] - &a[1] == 2, "rows");
  __ESBMC_assert(&a[3] - a == 3, "decayed array");
  __ESBMC_assert(&a + 1 - &a == 1, "whole array");
  __ESBMC_assert(&a[1][2] - &a[1][0] == 2, "elements");

  int(*p)[3] = &a[2];
  __ESBMC_assert(&a[0] - p == -2, "pointer variable");

  int b[2][4][3];
  __ESBMC_assert(&b[1] - &b[0] == 1, "planes");
  __ESBMC_assert(&b[1][3] - &b[1][0] == 3, "rows of a plane");
  return 0;
}
