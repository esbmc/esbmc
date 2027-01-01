int main()
{
  int a[2][3];
  __ESBMC_assert(&a[1] - &a[0] == 3, "rows");
  __ESBMC_assert(&a + 1 - &a == 6, "whole array");
  return 0;
}
