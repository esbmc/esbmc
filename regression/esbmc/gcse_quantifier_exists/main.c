int nondet_int(void);
int main(void)
{
  int i = nondet_int();
  __ESBMC_assume(i > 0 && i < 100);
  int x = i * 3 + 1;
  int y = i * 3 + 1;
  __ESBMC_assert(__ESBMC_exists(&i, i == 0 && i * 3 + 1 == 1), "i is 0");
  return 0;
}
