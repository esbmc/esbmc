// check() fails first, at k = 6. Its copy at the loop head then hid x == 5 from
// the step, which reported the second claim as proved.
void abort(void);
int nondet_int(void);

void check(int c)
{
  if (!c)
  {
    __ESBMC_assert(0, "error");
    abort();
  }
}
int main(void)
{
  unsigned x = 0;
  while (nondet_int())
    x++;
  check(x != 5);
  __ESBMC_assert(x != 7, "seven");
  return 0;
}
