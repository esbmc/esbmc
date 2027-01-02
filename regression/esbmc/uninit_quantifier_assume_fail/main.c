int main(void)
{
  int i = 0;
  int a[4];
  a[1] = 1;
  _Bool r = __ESBMC_exists(&i, i == 1 && a[i] == 1);
  __ESBMC_assert(!r, "reached");
  return 0;
}
