void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static int state;

int main(void)
{
  int *p = &state;
  *p = nondet_int();
  if (state)
    reach_error();
  return 0;
}
