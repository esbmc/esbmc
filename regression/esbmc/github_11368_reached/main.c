int nondet_int();

int main()
{
  int x = nondet_int();
  __ESBMC_assert(1, "marker");
  if (x > 0)
    __ESBMC_assume(0);
  else
    __ESBMC_assert(x <= 0, "else");
  for (int i = 0; i < 3; i++)
  {
    if (i == 1 && x)
      __ESBMC_assume(0);
    __ESBMC_assert(1, "in loop");
  }
  return 0;
}
