int main()
{
  int arr[8] = {0, 1, 0, 0, 0, 0, 0, 0};
  int i = 0, x = 0, y = 0;
  int c = i * 3 + 1;
  int d = i * 3 + 1;
  (__ESBMC_forall(&i, !(i >= 0 && i < 2) || arr[i * 3 + 1] == 1) ? x : y) = 5;
  __ESBMC_assert(x == 5, "arr[4] is 0, so y is written");
  return 0;
}
