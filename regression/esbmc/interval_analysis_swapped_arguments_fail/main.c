void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static void f(int a, int b)
{
  if (b == 1)
    reach_error();
  if (nondet_int())
    f(b, a);
}

int main(void)
{
  f(1, 2);
  return 0;
}
