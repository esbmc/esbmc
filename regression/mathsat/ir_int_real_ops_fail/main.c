int nondet_int(void);

int main()
{
  int a = nondet_int();
  __ESBMC_assume(a >= -20 && a < 0);
  __ESBMC_assert(a / 2 * 2 == a, "integer division discards the remainder");
  return 0;
}
