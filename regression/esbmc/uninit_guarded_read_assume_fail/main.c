int nondet_int(void);

int main(void)
{
  int x;
  int set = nondet_int();
  if (set)
    x = 1;
  if (set && x == 1)
    return 0;
  __ESBMC_assert(set, "set is zero");
  return 0;
}
