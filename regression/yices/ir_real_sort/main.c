int nondet_int(void);

int main()
{
  int a = nondet_int();
  __ESBMC_assume(a > 0 && a < 2);
  __ESBMC_assert(a == 1, "an int has no fractional values");
  return 0;
}
