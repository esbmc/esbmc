// The step takes the claim after the loop as a hypothesis at its head. It is not
// one for the candidate y == x, which only the iteration from x == 5 breaks.
extern void abort(void);
int nondet_int(void);

void reach_error(void)
{
  __ESBMC_assert(0, "error");
}

void check(int c)
{
  if (!c)
  {
    reach_error();
    abort();
  }
}

int main(void)
{
  unsigned x = 0, y = 0;
  unsigned *p = &y;
  while (nondet_int())
  {
    if (x == 5)
      *p += 1;
    x++;
    y++;
  }
  check(x != 5);
  __ESBMC_assert(y == x || (x & 15) != 10, "equal");
  return 0;
}
