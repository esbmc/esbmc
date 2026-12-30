void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static int limit = 3;
static void odd(int n);

static void even(int n)
{
  if (n > 0)
    odd(n - 1);
}

static void odd(int n)
{
  even(n - 1);
  if (limit == 3)
    reach_error();
}

int main(void)
{
  even(nondet_int());
  return 0;
}
