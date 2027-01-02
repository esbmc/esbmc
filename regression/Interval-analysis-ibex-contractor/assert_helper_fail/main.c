// The contractor reads the condition of check(), which it finds by what the
// function does.
extern void abort(void);
int nondet_int(void);

void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}

void check(_Bool cond)
{
  if (!cond)
  {
    reach_error();
    abort();
  }
}

void unused(int a, int b)
{
}

int main(void)
{
  int x = nondet_int();
  int y = nondet_int();
  __ESBMC_assume(x >= y);
  for (int i = 0; i < 3; i++)
    unused(x, y);
  check(x > y);
}
