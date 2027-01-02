int nondet_int(void);
int main(void)
{
  int i;
  int x;
  int set = nondet_int();
  if (set)
    x = 1;
  _Bool r = __ESBMC_forall(&i, !(set && i == 1) || x == 1);
  __ESBMC_assert(r, "set");
  return 0;
}
