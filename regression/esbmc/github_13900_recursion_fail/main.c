/* The interval analysis finds the call through p only once the states of the
   mutually recursive even and odd have settled. */
int nondet_int(void);

static int calls, g;
static void odd(void);

static void f(void)
{
  __ESBMC_assert(g == 0, "g is 0");
}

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
  if (calls == 1)
  {
    void (*p)(void) = f;
    g = 1;
    p();
  }
}

int main(void)
{
  f();
  even();
  return 0;
}
