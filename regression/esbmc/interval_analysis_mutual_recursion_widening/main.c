int nondet_int(void);

static int calls;
static void odd(void);

static void even(void)
{
  if (nondet_int())
    return;
  odd();
  calls++;
}

static void odd(void)
{
  if (nondet_int())
    return;
  even();
}

int main(void)
{
  even();
  __ESBMC_assert(calls <= 3, "one count per unwound call");
  return 0;
}
