// The copy of the check at the head stands between the havoc and the head.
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
  while (nondet_int())
  {
    x++;
    y += 2;
  }
  check(y != 5);
  return 0;
}
