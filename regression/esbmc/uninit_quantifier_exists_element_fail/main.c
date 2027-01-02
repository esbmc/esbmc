int main(void)
{
  int i = 2;
  int a[4];
  a[2] = 7;
  _Bool r = __ESBMC_exists(&i, i >= 1 && i < 3 && a[i] == 7);
  return r;
}
