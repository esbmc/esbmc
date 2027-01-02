int nondet_int(void);

int main(void)
{
  int set = nondet_int();
  int i = 5;
  int x;
  if (set)
    x = 1;
  return set && __ESBMC_forall(&i, !(i >= 0 && i < 2) || x == 1);
}
