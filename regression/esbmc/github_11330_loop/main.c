int nondet_int();

int main()
{
  int y = nondet_int();
  __ESBMC_assume(y > 0);
  for (int i = 0; i < 2; ++i)
  {
    if (i == 1)
      __ESBMC_assume(y < 0);
    __ESBMC_assert(y != -5, "pos");
  }
}
