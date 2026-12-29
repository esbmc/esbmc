void set(int *p)
{
  __ESBMC_requires(__ESBMC_is_fresh(p, sizeof(int)));
  __ESBMC_requires(*p > 0);
  __ESBMC_assigns(*p);
  __ESBMC_ensures(*p == 1);
  *p = 2;
}

int main(void)
{
  int x = 5;
  set(&x);
  return 0;
}
