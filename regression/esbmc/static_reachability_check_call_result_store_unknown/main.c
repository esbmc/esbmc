void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}

int nondet_int(void);
static int lock = 1;
static int other = 1;

static int two(void)
{
  return 2;
}

int main(void)
{
  int *p = nondet_int() ? &lock : &other;
  // The store may change lock, whose address is taken.
  *p = two();
  if (lock != 1)
    reach_error();
  return 0;
}
