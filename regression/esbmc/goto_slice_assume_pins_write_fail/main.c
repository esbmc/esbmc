// Symex turns the assumed p == &g into p = &g, so the store reaches g.
int g = 7;
int *nondet_ptr(void);
int main(void)
{
  int *p = nondet_ptr();
  __ESBMC_assume(p == &g);
  *p = 5;
  __ESBMC_assert(g == 7, "g unchanged");
  return 0;
}
