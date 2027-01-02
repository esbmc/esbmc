int main(void)
{
  int i;
  int a[4];
  a[2] = 7;
  _Bool r = __ESBMC_exists(&i, i == 2 && a[i] == 7);
  __ESBMC_assert(r, "found");
  return 0;
}
