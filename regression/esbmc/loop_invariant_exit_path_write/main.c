unsigned nondet_uint(void);

static int weed(char *buf, unsigned n)
{
  buf[n - 1] -= 1;
  return 1;
}

static int digits(char *buf, unsigned e)
{
  unsigned i = 0;
  unsigned long remainder = nondet_uint() & ((1UL << e) - 1);
  unsigned long threshold = nondet_uint() & ((1UL << e) - 1);
  __ESBMC_loop_invariant(
    remainder < (1UL << e) && threshold < (1UL << e) && i < 16);
  while (1)
  {
    remainder *= 10;
    threshold *= 10;
    __ESBMC_assert((remainder >> e) < 10, "one decimal digit");
    unsigned long r = remainder & ((1UL << e) - 1);
    if (i == 15 || r < threshold)
      return weed(buf, i + 1);
    buf[i] = '0' + (remainder >> e);
    ++i;
    remainder = r;
  }
}

int main(void)
{
  char buf[16];
  return digits(buf, 20);
}
