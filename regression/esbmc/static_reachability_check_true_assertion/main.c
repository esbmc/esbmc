int nondet_int(void);

int main(void)
{
  int x = 3;
  while (nondet_int())
    x = 3;
  __ESBMC_assert(x == 3, "x keeps its value");
  return 0;
}
