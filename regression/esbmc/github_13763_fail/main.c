int nondet_int(void);

int main(void)
{
  unsigned long a = 1, b = 1, c = 1, d = 1;
  while (nondet_int())
  {
    __ESBMC_assert(a * b == c * d, "equal products"); /* 4 * 6 != 4 * 7 */
    a = a * 3 + 1;
    c = c * 3 + 1;
    b = b * 5 + 1;
    d = d * 5 + 2;
  }
  return 0;
}
