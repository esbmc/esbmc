int g = 7;
int *nondet_ptr(void);
int main(void)
{
  int *p = nondet_ptr();
  __ESBMC_assume(p == &g);
  *p = 5;
  __ESBMC_assert(g == 5, "g written");
  return 0;
}
