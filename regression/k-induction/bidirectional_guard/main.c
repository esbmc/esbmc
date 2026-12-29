unsigned nondet_uint(void);

int main(void)
{
  unsigned input = nondet_uint();
  __ESBMC_assume(input < 5);
  unsigned x = 0;
  do
  {
    x++;
    if (x == 3)
      __ESBMC_assume(input > 8);
    __ESBMC_assert(x != 5, "five");
  } while (x < 5);
}
