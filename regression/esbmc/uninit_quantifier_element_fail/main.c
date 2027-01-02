int main(void)
{
  int i = 0;
  int a[4];
  a[0] = 1;
  _Bool r = __ESBMC_forall(&i, !(i >= 0 && i < 2) || a[i] == 1);
  return r;
}
