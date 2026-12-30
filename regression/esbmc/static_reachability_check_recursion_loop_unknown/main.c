void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static void odd(void);

static void even(void)
{
  while (nondet_int())
    odd();
}

static void odd(void)
{
  even();
  reach_error();
}

int main(void)
{
  even();
  return 0;
}
