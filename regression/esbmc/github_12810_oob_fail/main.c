struct wrapper
{
  int *a;
};

int main()
{
  int x = 1, y = 2;
  int *ps[2] = {&x, &y};
  unsigned i;
  __ESBMC_assume(i <= 2);
  struct wrapper *w = (struct wrapper *)ps + i;
  struct wrapper k = *w;
  return 0;
}
