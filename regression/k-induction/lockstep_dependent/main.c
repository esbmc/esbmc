// z == x is inductive only together with y == x.
int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0, z = 0;
  unsigned *q = &z;
  while (nondet_int())
  {
    if (y != x)
      *q += 1;
    x++;
    y++;
    z++;
  }
  __ESBMC_assert(z == x, "equal");
  return 0;
}
