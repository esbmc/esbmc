/* esbmc/esbmc#13211: the instance check(n) raises is inductive, the one in the
   loop is not, so only the forward condition proves the assertion. */
int nondet_int(void);

void check(int v)
{
  __ESBMC_assert(v != 6, "v is not 6");
}

int main(void)
{
  int n = nondet_int(), y = 1;
  __ESBMC_assume(n < 6);
  check(n);
  for (int i = 0; i < 3; i++)
  {
    y += 2;
    check(y);
  }
  return 0;
}
