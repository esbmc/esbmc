int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  for (int i = 0; i < 5; i++)
    __ESBMC_assert(i != 3 || x != 7, "x is not 7");
  return 0;
}
