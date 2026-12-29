int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  __ESBMC_assume(x > 0 && x < 100);
  __ESBMC_assert(x * 2 > x + 50, "doubling a positive int grows it");
  return 0;
}
