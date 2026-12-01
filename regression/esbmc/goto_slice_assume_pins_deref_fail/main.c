// Symex pins x, read through *pp, to &a; the store to a then reaches *x.
int a;
int *nondet_ptr(void);
int main(void)
{
  int *x = nondet_ptr();
  int **pp = &x;
  __ESBMC_assume(*pp == &a);
  a = 1;
  __ESBMC_assert(*x == 2, "reads a");
  return 0;
}
