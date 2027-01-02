// The copy of check() at the loop head kept its abort(), so the step took the
// unselected claim x != 5 for granted.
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
