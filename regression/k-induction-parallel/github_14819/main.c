int nondet_int(void);

int main(void)
{
  int x = 1;
  while (1)
  {
    __ESBMC_assert(x == 1, "x is 1");
    x = 1;
  }
}
