int nondet_int();

void f(int x)
{
  if (nondet_int())
  {
    __ESBMC_assume(x != 0);
    __ESBMC_assert(x != 0, "nonzero");
  }
}

int main()
{
  int a = nondet_int();
  f(0);
  __ESBMC_assert(a != 3, "fails");
  f(a);
  return 0;
}
