// z == x is preserved only where y == x holds, which the fifth iteration
// breaks: dropping y == x has to drop z == x too.
int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0, z = 0;
  unsigned *p = &y, *q = &z;
  while (nondet_int())
  {
    if (y != x)
      *q += 1;
    x++;
    y++;
    z++;
    if (x == 5)
      *p += 1;
  }
  __ESBMC_assert(z == x, "equal");
  return 0;
}
