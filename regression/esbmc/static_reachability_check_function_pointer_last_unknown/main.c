void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static int state;
static int keep(void)
{
  return 0;
}
static int set(void)
{
  state = 1;
  return 1;
}

int main(void)
{
  int (*f)(void) = nondet_int() ? keep : set;
  int result = 0;
  result = f();
  if (state)
    reach_error();
  return 0;
}
