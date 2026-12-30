static int g;
static int seen;

void f(void)
{
  seen = g;
}

int main(void)
{
  void (*p)(void) = f;
  f();
  g = 1;
  p();
  __ESBMC_assert(seen == 1, "f read the new value of g");
  return 0;
}
