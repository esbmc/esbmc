static int weed(char *buf, unsigned n)
{
  buf[n - 1] -= 1;
  return 1;
}

static int count(char *buf)
{
  unsigned x = 0;
  __ESBMC_loop_invariant(x != 7);
  while (1)
  {
    x += 2;
    if (x > 10)
      return weed(buf, 1);
  }
}

int main(void)
{
  char buf[4] = {1, 1, 1, 1};
  return count(buf);
}
