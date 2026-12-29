int nondet_int(void);

int main()
{
  int x = nondet_int();
  __ESBMC_assume(x > 5);
  __ESBMC_assume(x < 3);
  __ESBMC_assert(0, "vacuous");
  return 0;
}
