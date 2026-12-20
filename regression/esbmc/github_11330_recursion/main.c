int nondet_int();

void f(int deep, int y)
{
  for (int i = 0; i < 2; i++)
  {
    if (deep)
      f(0, 1);
    if (deep && i == 1)
      __ESBMC_assume(y < 0);
    __ESBMC_assert(y > 0, "pos");
  }
}

int main()
{
  int y = nondet_int();
  __ESBMC_assume(y > 0);
  f(1, y);
}
