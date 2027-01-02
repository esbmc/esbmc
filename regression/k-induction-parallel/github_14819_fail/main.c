int nondet_int(void);

int main(void)
{
  int x = nondet_int() != 7;
  while (1)
  {
    __ESBMC_assert(x == 1, "x is 1");
    x = 1;
  }
}
