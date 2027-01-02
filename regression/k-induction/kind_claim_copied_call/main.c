// While every claim is checked, the copy of check() is the induction
// hypothesis.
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
  unsigned x = 0, y = 0;
  while (nondet_int())
  {
    x++;
    y++;
  }
  check(x == y);
  return 0;
}
