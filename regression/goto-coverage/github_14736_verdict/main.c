int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  if (x > 0)
    x = 0;
  __ESBMC_assert(x <= 0, "x is not positive");
  return 0;
}
