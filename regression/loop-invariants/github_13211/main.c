_Bool nondet_bool(void);
int nondet_int(void);

void check(int v)
{
  __ESBMC_assert(v != 6, "v is not 6");
}

int main(void)
{
  int n = nondet_int(), y = 0;
  __ESBMC_assume(n < 6);
  check(n);
  while (nondet_bool())
  {
    if (y < 5)
      y++;
    check(y);
  }
  return 0;
}
