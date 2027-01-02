// Each path through the body adds the same to x and y, by way of copies and a
// narrower cast, and the loop has two exits.
int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0;
  while (nondet_int())
  {
    unsigned old = x;
    if (nondet_int())
      break;
    if (nondet_int())
    {
      x = old + 3;
      y += 3;
    }
    else
    {
      y = y + 5 - 2;
      x = (unsigned)((int)old + 1) + 2;
    }
  }
  __ESBMC_assert(x == y, "equal");
  return 0;
}
