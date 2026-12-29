int nondet_int();

int main()
{
  int x = nondet_int();
  if (x > 3)
    __ESBMC_assert(x != 2, "x is above 3");
  return 0;
}
