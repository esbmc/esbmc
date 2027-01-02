int nondet_int(void);
int main(void)
{
  int i = nondet_int();
  __ESBMC_assume(i > 0 && i < 100);
  int x = i * 3 + 1;
  int y = i * 3 + 1;
  _Bool r = __ESBMC_forall(&i, !(i > 0 && i < 100) || i * 3 + 1 == y);
  __ESBMC_assert(r, "must fail");
  return 0;
}
