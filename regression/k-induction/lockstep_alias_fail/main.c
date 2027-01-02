// The generator does not see that *p is y. Assuming its candidate would prove
// the claim at k = 2, before the base case reaches the fifth iteration.
int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0;
  unsigned *p = &y;
  while (nondet_int())
  {
    x++;
    y++;
    if (x == 5)
      *p += 1;
  }
  __ESBMC_assert(y == x, "equal");
  return 0;
}
