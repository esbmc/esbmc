int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  if (x > 0)
    x = 1;
  __ESBMC_assert(x == 1, "x is 1");
  return 0;
}
