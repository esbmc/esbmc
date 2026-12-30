int nondet_int();

int main()
{
  int x = nondet_int();
  __ESBMC_assert((x & ~1 & ~4) == 0, "and");
  return 0;
}
