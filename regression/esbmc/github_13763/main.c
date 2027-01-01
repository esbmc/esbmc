int nondet_int(void);

int main(void)
{
  unsigned long a = 1, b = 1, c = 1, d = 1;
  while (nondet_int())
  {
    __ESBMC_assert(a == c && b == d, "equal factors");
    __ESBMC_assert(a * b == c * d, "equal products");
    a = a * 3 + 1;
    c = c * 3 + 1;
    b = b * 5 + 1;
    d = d * 5 + 1;
  }
  return 0;
}
