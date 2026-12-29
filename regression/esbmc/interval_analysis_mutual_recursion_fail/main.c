int nondet_int(void);

static int calls;
static void odd(void);

static void even(void)
{
  if (nondet_int())
    return;
  odd();
  calls = 1;
}

static void odd(void)
{
  even();
  __ESBMC_assert(calls == 0, "even wrote calls");
}

int main(void)
{
  even();
  return 0;
}
