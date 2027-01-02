int b[4] = {0, 1, 0, 0};

int main(void)
{
  int i;
  int a[4];
  int *p = b;
  a[1] = 1;
  _Bool r = __ESBMC_forall(&i, !(i >= 0 && i < 4 && p[i] == 1) || a[i] == 1);
  __ESBMC_assert(r, "set");
  return 0;
}
