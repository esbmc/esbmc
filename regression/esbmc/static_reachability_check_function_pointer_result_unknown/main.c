void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static int state;
static int set(void)
{
  state = 0;
  return 1;
}
static int keep(void)
{
  return 0;
}

int main(void)
{
  int (*f)(void) = nondet_int() ? set : keep;
  int result = 0;
  result = f();
  if (state || result)
    reach_error();
  return 0;
}
